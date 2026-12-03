# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generalized-coordinate multibody solver using Simple's Proximal-ADMM (PADMM) NCP algorithm."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import warp as wp

from ...core.types import override
from ...sim import BodyFlags, Contacts, Control, JointTargetMode, JointType, Model, ModelFlags, State, StateFlags
from ...sim.collide import _estimate_rigid_contact_max
from ..featherstone.kernels import (
    accumulate_free_distance_joint_f_to_body_force,
    compute_com_transforms,
    compute_spatial_inertia,
    convert_free_distance_joint_f_public_to_internal,
    convert_free_distance_joint_qd_internal_to_public,
    convert_free_distance_joint_qd_public_to_internal,
    copy_kinematic_joint_state,
    correct_free_distance_body_pose_from_world_twist,
    eval_fk_with_velocity_conversion,
    eval_fk_with_velocity_conversion_from_joint_starts,
    eval_rigid_fk,
    eval_rigid_id,
    integrate_generalized_joints,
    reconstruct_free_distance_joint_q_from_body_pose,
    zero_kinematic_body_forces,
    zero_kinematic_joint_qdd,
)
from ..solver import SolverBase, warn_unsupported_friction_modes
from .config import SimplePADMMConfig, SimpleSolverConfig, SimpleStabilizationConfig
from .kernels_constraints import (
    accumulate_constraint_impulses,
    build_constraint_W_and_rhs,
    clear_world_constraint_counts,
    detect_bounded_joint_constraints,
    detect_joint_limits,
    make_extract_contacts_kernel,
    populate_contact_forces_observable,
    update_warmstart_cache,
    warmstart_constraints,
)
from .kernels_dynamics import (
    compute_body_acceleration,
    eval_rnea_bias_and_implicit_pd,
    make_apply_constraint_impulse_kernel,
    make_crba_and_cholesky_kernel,
    make_unconstrained_free_velocity_kernel,
)
from .kernels_padmm import (
    PADMM_WORK_SLOTS,
    make_assemble_precond_cholesky_kernel,
    make_solve_padmm_loop_kernel,
    write_world_residual,
)
from .types import (
    DUAL_RESIDUAL_DELASSUS,
    PENALTY_UPDATE_BALANCED,
    SimplePADMMStatus,
    make_padmm_config_struct,
    make_stabilization_struct,
)

logger = logging.getLogger(__name__)

__all__ = ["SolverSimple"]


@wp.kernel(enable_backward=False)
def _reset_warmstart_masked(
    world_mask: wp.array[wp.bool],
    prev_n_bnd: wp.array[wp.int32],
    prev_n_lim: wp.array[wp.int32],
    prev_n_con: wp.array[wp.int32],
):
    w = wp.tid()
    if world_mask[w]:
        prev_n_bnd[w] = 0
        prev_n_lim[w] = 0
        prev_n_con[w] = 0


class SolverSimple(SolverBase):
    """Generalized-coordinate rigid multibody solver powered by Simple's Proximal-ADMM (PADMM) algorithm.

    Combines Featherstone reduced-coordinate multibody dynamics (RNEA and O(N·d) CRBA
    with implicit PD/damping/armature) with Simple's Proximal-ADMM solver for Nonlinear
    Complementarity Problems (NCPs) over frictional contacts, unilateral joint limits,
    and box-bounded joint friction and effort-limited actuators.

    Because kinematic tree constraints are satisfied identically by the generalized
    coordinates, the Delassus operator is restricted solely to inequality constraints
    (contacts, active joint limits, and bounded joint constraints), yielding zero joint
    drift and compact GPU-resident Cholesky + PADMM solves.

    .. experimental::

        :class:`SolverSimple` is experimental and its API and configuration options may
        change without a deprecation period.

    References:
        - Carpentier, Justin, Quentin Le Lidec, and Louis Montaut.
          From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach.
          Robotics: Science and Systems (RSS), 2024.
        - Featherstone, Roy. Rigid Body Dynamics Algorithms. Springer US, 2008.
    """

    Config = SimpleSolverConfig
    PADMMConfig = SimplePADMMConfig
    StabilizationConfig = SimpleStabilizationConfig

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.BODY_QDD,
            SolverBase.ObservableKind.CONTACT_F,
            SolverBase.ObservableKind.SOLVER_RESIDUAL,
        }
    )

    def __init__(
        self,
        model: Model,
        *,
        config: SimpleSolverConfig | None = None,
    ):
        """Initialize :class:`SolverSimple` for the given :class:`~newton.Model`.

        Args:
            model: The Newton model to simulate.
            config: Optional solver configuration. Uses :class:`SimpleSolverConfig` defaults if omitted.

        Raises:
            ValueError: If ``model`` contains unsupported :attr:`~newton.JointType.ROD` joints.
        """
        if model._has_rod_joints and JointType.ROD in model.joint_type.numpy():  # pyright: ignore[reportPrivateUsage]
            raise ValueError("SolverSimple does not support JointType.ROD joints.")

        super().__init__(model)
        warn_unsupported_friction_modes(model, "SolverSimple")

        self._config = SimpleSolverConfig() if config is None else config
        self._config.validate()

        self._device = model.device
        self._num_worlds = max(int(model.world_count), 1)
        self._is_cuda = wp.get_device(self._device).is_cuda
        self._block_dim = self._config.block_dim if self._is_cuda else 1

        # Build on-device configuration structs
        self._stab_struct = make_stabilization_struct(self._config.stabilization)
        self._padmm_struct = make_padmm_config_struct(self._config.padmm)

        # Precompile specialized kernels
        self._extract_contacts_kernel = make_extract_contacts_kernel(
            self._config.friction_mix_mode,
            self._config.restitution_mix_mode,
            self._config.stabilization.cull_unreachable_contacts,
        )
        self._crba_cholesky_kernel = make_crba_and_cholesky_kernel(self._block_dim)
        self._unconstrained_vel_kernel = make_unconstrained_free_velocity_kernel(self._block_dim)
        self._apply_impulse_kernel = make_apply_constraint_impulse_kernel(self._block_dim)

        # Build topology, inertial buffers, and solver workspaces
        self._build_topology(model)
        use_adaptive_rho = self._padmm_struct.penalty_update_method == PENALTY_UPDATE_BALANCED
        self._assemble_cholesky_kernel = make_assemble_precond_cholesky_kernel(
            self._block_dim,
            self._has_multi_art,
            not use_adaptive_rho,
        )
        self._solve_padmm_kernel = make_solve_padmm_loop_kernel(
            self._block_dim,
            use_adaptive_rho,
            self._padmm_struct.dual_residual_mode == DUAL_RESIDUAL_DELASSUS,
        )
        self._allocate_dynamics_buffers(model)
        self._allocate_constraint_buffers(model)

    @property
    def config(self) -> SimpleSolverConfig:
        """Return the active solver configuration."""
        return self._config

    @property
    def status(self) -> wp.array[SimplePADMMStatus]:
        """Per-world terminal PADMM status on the simulation device."""
        return self._status

    def _build_topology(self, model: Model) -> None:
        """Extract articulation/world/body mappings and kinematic-body metadata on host."""
        self.has_kinematic_bodies = False
        self.has_kinematic_joints = False
        self.descendant_free_distance_joint_indices = None
        self.descendant_free_distance_articulation_indices = None
        self.descendant_free_distance_refresh_joint_starts = None

        body_flags = model.body_flags.numpy() if model.body_count else np.empty(0, dtype=np.int32)
        kinematic_mask = (body_flags & int(BodyFlags.KINEMATIC)) != 0
        self.has_kinematic_bodies = bool(np.any(kinematic_mask))

        body_world = model.body_world.numpy() if model.body_count else np.empty(0, dtype=np.int32)
        joint_type = model.joint_type.numpy() if model.joint_count else np.empty(0, dtype=np.int32)
        joint_parent = model.joint_parent.numpy() if model.joint_count else np.empty(0, dtype=np.int32)
        joint_child = model.joint_child.numpy() if model.joint_count else np.empty(0, dtype=np.int32)
        joint_qd_start = model.joint_qd_start.numpy() if model.joint_count else np.zeros(1, dtype=np.int32)

        art_count = int(model.articulation_count)
        art_start = model.articulation_start.numpy()[:art_count] if art_count else np.empty(0, dtype=np.int32)
        art_end = model.articulation_end.numpy()[:art_count] if art_count else np.empty(0, dtype=np.int32)

        body_joint_np = np.full(model.body_count, -1, dtype=np.int32)
        body_art_np = np.full(model.body_count, -1, dtype=np.int32)
        joint_art_np = np.full(model.joint_count, -1, dtype=np.int32)
        art_world_np = np.zeros(art_count, dtype=np.int32)
        art_dof_start_np = np.zeros(art_count, dtype=np.int32)
        art_dof_count_np = np.zeros(art_count, dtype=np.int32)
        art_H_start_np = np.zeros(art_count, dtype=np.int32)

        world_art_counts = np.zeros(self._num_worlds, dtype=np.int32)
        h_offset = 0
        for a in range(art_count):
            j0 = int(art_start[a])
            j1 = int(art_end[a])
            d0 = int(joint_qd_start[j0])
            d1 = int(joint_qd_start[j1])
            n_dofs = d1 - d0
            art_dof_start_np[a] = d0
            art_dof_count_np[a] = n_dofs
            art_H_start_np[a] = h_offset
            h_offset += n_dofs * n_dofs

            w = int(body_world[joint_child[j0]]) if j0 < j1 else 0
            if w < 0:
                w = 0
            art_world_np[a] = w
            world_art_counts[w] += 1

            for j in range(j0, j1):
                joint_art_np[j] = a
                c = int(joint_child[j])
                body_joint_np[c] = j
                body_art_np[c] = a
                if kinematic_mask[c]:
                    self.has_kinematic_joints = True

        self._H_size = h_offset
        self._max_art_dofs = int(art_dof_count_np.max()) if art_count else 0
        self._has_multi_art = bool(np.any(world_art_counts > 1))

        # Descendant FREE/DISTANCE joint handling (matching SolverFeatherstone)
        if model.joint_count:
            desc_mask = ((joint_type == int(JointType.FREE)) | (joint_type == int(JointType.DISTANCE))) & (
                joint_parent >= 0
            )
            desc_mask &= ~kinematic_mask[joint_child]
            if np.any(desc_mask):
                joint_indices = np.flatnonzero(desc_mask)
                self.descendant_free_distance_joint_indices = wp.array(
                    joint_indices, dtype=wp.int32, device=self._device
                )
                art_indices = []
                refresh_starts = []
                for a in range(art_count):
                    j0 = int(art_start[a])
                    j1 = int(art_end[a])
                    offsets = np.flatnonzero(desc_mask[j0:j1])
                    if offsets.size > 0:
                        art_indices.append(a)
                        refresh_starts.append(j0 + int(offsets[0]))
                if art_indices:
                    self.descendant_free_distance_articulation_indices = wp.array(
                        art_indices, dtype=wp.int32, device=self._device
                    )
                    self.descendant_free_distance_refresh_joint_starts = wp.array(
                        refresh_starts, dtype=wp.int32, device=self._device
                    )

        with wp.ScopedDevice(self._device):
            self._body_joint = wp.array(body_joint_np, dtype=wp.int32)
            self._body_art = wp.array(body_art_np, dtype=wp.int32)
            self._joint_art = wp.array(joint_art_np, dtype=wp.int32)
            self._art_world = wp.array(art_world_np, dtype=wp.int32)
            self._art_dof_start = wp.array(art_dof_start_np, dtype=wp.int32)
            self._art_dof_count = wp.array(art_dof_count_np, dtype=wp.int32)
            self._art_H_start = wp.array(art_H_start_np, dtype=wp.int32)

        # Estimate per-world bounded and limit capacities
        world_max_bnd = np.zeros(self._num_worlds, dtype=np.int32)
        world_max_lim = np.zeros(self._num_worlds, dtype=np.int32)
        if model.joint_count:
            joint_dof_dim = model.joint_dof_dim.numpy()
            joint_limit_lower = model.joint_limit_lower.numpy()
            joint_limit_upper = model.joint_limit_upper.numpy()
            joint_friction = model.joint_friction.numpy()
            joint_effort_limit = model.joint_effort_limit.numpy()
            joint_target_mode = model.joint_target_mode.numpy()
            joint_target_ke = model.joint_target_ke.numpy()
            joint_target_kd = model.joint_target_kd.numpy()

            for j in range(model.joint_count):
                a = int(joint_art_np[j])
                if a < 0 or kinematic_mask[joint_child[j]]:
                    continue
                jtype = int(joint_type[j])
                if jtype not in (int(JointType.PRISMATIC), int(JointType.REVOLUTE), int(JointType.D6)):
                    continue
                w = int(art_world_np[a])
                d0 = int(joint_qd_start[j])
                axis_count = int(joint_dof_dim[j, 0] + joint_dof_dim[j, 1])
                for k in range(axis_count):
                    d = d0 + k
                    if self._config.enable_joint_limits and (
                        joint_limit_lower[d] > -1.0e5 or joint_limit_upper[d] < 1.0e5
                    ):
                        world_max_lim[w] += 1
                    if self._config.enable_joint_friction and (
                        np.isfinite(joint_friction[d]) and joint_friction[d] >= self._config.joint_friction_threshold
                    ):
                        world_max_bnd[w] += 1
                    if self._config.enable_effort_limits and (
                        0.0 < joint_effort_limit[d] < self._config.effort_limit_threshold
                    ):
                        mode = int(joint_target_mode[d])
                        if mode in (int(JointTargetMode.POSITION), int(JointTargetMode.POSITION_VELOCITY)) and (
                            joint_target_ke[d] > 0.0 or joint_target_kd[d] > 0.0
                        ):
                            world_max_bnd[w] += 1
                        elif mode == int(JointTargetMode.VELOCITY) and joint_target_kd[d] > 0.0:
                            world_max_bnd[w] += 1

        self._max_bnd_per_world = int(world_max_bnd.max()) if self._num_worlds else 0
        self._max_lim_per_world = int(world_max_lim.max()) if self._num_worlds else 0

        # Estimate per-world contact capacity
        if self._config.max_contacts_per_world is not None:
            self._max_con_per_world = int(self._config.max_contacts_per_world)
        else:
            if model.rigid_contact_max is not None and model.rigid_contact_max > 0:
                per_world = (int(model.rigid_contact_max) + self._num_worlds - 1) // self._num_worlds
            else:
                estimated = _estimate_rigid_contact_max(model)
                per_world = (estimated + self._num_worlds - 1) // self._num_worlds
            # Cap automatic allocation to keep GPU memory compact on heightfield/mesh scenes
            self._max_con_per_world = max(min(per_world, 128), 16) if model.shape_count > 0 else 0

        self._max_rows_per_world = self._max_bnd_per_world + self._max_lim_per_world + 3 * self._max_con_per_world
        self._max_entities_per_world = self._max_bnd_per_world + self._max_lim_per_world + self._max_con_per_world

    def _allocate_dynamics_buffers(self, model: Model) -> None:
        """Allocate Featherstone / CRBA scratch buffers on device."""
        with wp.ScopedDevice(self._device):
            if model.body_count:
                self._body_I_m = wp.empty((model.body_count,), dtype=wp.spatial_matrix)
                self._body_X_com = wp.empty((model.body_count,), dtype=wp.transform)
                self._update_body_inertial_buffers()

                self._body_q_prev = wp.empty_like(model.body_q)
                self._body_qd_fk = wp.empty_like(model.body_qd)
                self._body_q_com = wp.empty_like(model.body_q)
                self._body_solve_origin = wp.zeros((model.body_count,), dtype=wp.vec3)
                self._body_I_s = wp.empty((model.body_count,), dtype=wp.spatial_matrix)
                self._body_Ic_s = wp.empty((model.body_count,), dtype=wp.spatial_matrix)
                self._body_v_s = wp.empty((model.body_count,), dtype=wp.spatial_vector)
                self._body_a_s = wp.empty((model.body_count,), dtype=wp.spatial_vector)
                self._body_f_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector)
                self._body_f_ext = wp.empty((model.body_count,), dtype=wp.spatial_vector)
                self._body_ft_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector)
                self._body_q_obs = wp.empty((model.body_count,), dtype=wp.transform)

            if model.joint_count:
                dof_count = model.joint_dof_count
                self._joint_qd_internal_in = wp.empty((dof_count,), dtype=wp.float32)
                self._joint_qd_internal_out = wp.empty((dof_count,), dtype=wp.float32)
                self._joint_f_internal = wp.empty((dof_count,), dtype=wp.float32)
                self._joint_S_s = wp.empty((dof_count,), dtype=wp.spatial_vector)
                self._tau_eff = wp.empty((dof_count,), dtype=wp.float32)
                self._diag_implicit = wp.empty((dof_count,), dtype=wp.float32)
                self._joint_qdd_free = wp.empty((dof_count,), dtype=wp.float32)
                self._joint_v_free = wp.empty((dof_count,), dtype=wp.float32)
                self._u_constraint = wp.zeros((dof_count,), dtype=wp.float32)
                self._joint_qdd = wp.zeros((dof_count,), dtype=wp.float32)
                self._H_L = wp.zeros((max(self._H_size, 1),), dtype=wp.float32)
                self._H_L_col = wp.zeros((max(self._H_size, 1),), dtype=wp.float32)
                self._H_inv_diag = wp.zeros((max(dof_count, 1),), dtype=wp.float32)

    def _allocate_constraint_buffers(self, model: Model) -> None:
        """Allocate per-world constraint, Delassus, PADMM, and warm-start buffers on device."""
        W = self._num_worlds
        max_bnd = max(self._max_bnd_per_world, 1)
        max_lim = max(self._max_lim_per_world, 1)
        max_con = max(self._max_con_per_world, 1)
        max_rows = max(self._max_rows_per_world, 1)
        max_dofs = max(self._max_art_dofs, 1)

        with wp.ScopedDevice(self._device):
            self._world_n_bnd = wp.zeros((W,), dtype=wp.int32)
            self._world_n_lim = wp.zeros((W,), dtype=wp.int32)
            self._world_n_con = wp.zeros((W,), dtype=wp.int32)
            self._world_dim = wp.zeros((W,), dtype=wp.int32)

            # Bounded joint constraints
            self._bnd_dof = wp.zeros((W, max_bnd), dtype=wp.int32)
            self._bnd_art = wp.zeros((W, max_bnd), dtype=wp.int32)
            self._bnd_lower = wp.zeros((W, max_bnd), dtype=wp.float32)
            self._bnd_upper = wp.zeros((W, max_bnd), dtype=wp.float32)
            self._bnd_compliance = wp.zeros((W, max_bnd), dtype=wp.float32)
            self._bnd_bias = wp.zeros((W, max_bnd), dtype=wp.float32)
            self._bnd_key = wp.zeros((W, max_bnd), dtype=wp.int32)

            # Unilateral joint limits
            self._lim_dof = wp.zeros((W, max_lim), dtype=wp.int32)
            self._lim_art = wp.zeros((W, max_lim), dtype=wp.int32)
            self._lim_side = wp.zeros((W, max_lim), dtype=wp.float32)
            self._lim_bias = wp.zeros((W, max_lim), dtype=wp.float32)
            self._lim_compliance = wp.zeros((W, max_lim), dtype=wp.float32)
            self._lim_key = wp.zeros((W, max_lim), dtype=wp.int32)

            # Unilateral frictional contacts
            self._con_body_a = wp.zeros((W, max_con), dtype=wp.int32)
            self._con_body_b = wp.zeros((W, max_con), dtype=wp.int32)
            self._con_art_a = wp.zeros((W, max_con), dtype=wp.int32)
            self._con_art_b = wp.zeros((W, max_con), dtype=wp.int32)
            self._con_pos_a = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_pos_b = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_t1 = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_t2 = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_n = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_mu = wp.zeros((W, max_con), dtype=wp.float32)
            self._con_eps = wp.zeros((W, max_con), dtype=wp.float32)
            self._con_bias_n = wp.zeros((W, max_con), dtype=wp.float32)
            self._con_compliance_n = wp.zeros((W, max_con), dtype=wp.float32)
            self._con_surf_vel = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._con_pair_key = wp.zeros((W, max_con), dtype=wp.int64)
            self._con_newton_idx = wp.zeros((W, max_con), dtype=wp.int32)
            self._con_swapped = wp.zeros((W, max_con), dtype=wp.int32)

            # Row-level Delassus projection data
            self._row_art0 = wp.full((W, max_rows), -1, dtype=wp.int32)
            self._row_art1 = wp.full((W, max_rows), -1, dtype=wp.int32)
            self._row_min_dof0 = wp.zeros((W, max_rows), dtype=wp.int32)
            self._row_min_dof1 = wp.zeros((W, max_rows), dtype=wp.int32)
            self._row_W1 = wp.zeros((W * max_rows * max_dofs,), dtype=wp.float32)
            self._row_W0 = (
                wp.zeros((W * max_rows * max_dofs,), dtype=wp.float32)
                if self._has_multi_art
                else wp.zeros((1,), dtype=wp.float32)
            )
            self._row_vf = wp.zeros((W, max_rows), dtype=wp.float32)
            self._row_compliance = wp.zeros((W, max_rows), dtype=wp.float32)
            self._row_bound_lower = wp.zeros((W, max_rows), dtype=wp.float32)
            self._row_bound_upper = wp.zeros((W, max_rows), dtype=wp.float32)

            # Delassus matrix and packed PADMM workspace
            self._G_col = wp.zeros((W, max_rows * max_rows), dtype=wp.float32)
            self._L_mat = wp.zeros((W, max_rows * max_rows), dtype=wp.float32)
            self._padmm_work = wp.zeros((W, PADMM_WORK_SLOTS, max_rows), dtype=wp.float32)

            # Warmstart input & terminal solution
            self._init_lam = wp.zeros((W, max_rows), dtype=wp.float32)
            self._init_vel = wp.zeros((W, max_rows), dtype=wp.float32)
            self._sol_lam = wp.zeros((W, max_rows), dtype=wp.float32)
            self._sol_vel = wp.zeros((W, max_rows), dtype=wp.float32)
            self._status = wp.zeros((W,), dtype=SimplePADMMStatus)

            # Persistent previous-step warmstart caches
            self._prev_n_bnd = wp.zeros((W,), dtype=wp.int32)
            self._prev_bnd_key = wp.zeros((W, max_bnd), dtype=wp.int32)
            self._prev_bnd_lam = wp.zeros((W, max_bnd), dtype=wp.float32)
            self._prev_bnd_vel = wp.zeros((W, max_bnd), dtype=wp.float32)

            self._prev_n_lim = wp.zeros((W,), dtype=wp.int32)
            self._prev_lim_key = wp.zeros((W, max_lim), dtype=wp.int32)
            self._prev_lim_lam = wp.zeros((W, max_lim), dtype=wp.float32)
            self._prev_lim_vel = wp.zeros((W, max_lim), dtype=wp.float32)

            self._prev_n_con = wp.zeros((W,), dtype=wp.int32)
            self._prev_con_key = wp.zeros((W, max_con), dtype=wp.int64)
            self._prev_con_pos = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._prev_con_f_world = wp.zeros((W, max_con), dtype=wp.vec3f)
            self._prev_con_v_world = wp.zeros((W, max_con), dtype=wp.vec3f)

    def _update_body_inertial_buffers(self) -> None:
        """Re-derive spatial inertia and COM transform buffers from model inertial arrays."""
        model = self.model
        if not model.body_count:
            return
        wp.launch(
            compute_spatial_inertia,
            dim=model.body_count,
            inputs=[model.body_inertia, model.body_mass],
            outputs=[self._body_I_m],
            device=self._device,
        )
        wp.launch(
            compute_com_transforms,
            dim=model.body_count,
            inputs=[model.body_com],
            outputs=[self._body_X_com],
            device=self._device,
        )

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        if flags & ModelFlags.BODY_INERTIAL_PROPERTIES and self.model.body_count:
            self._update_body_inertial_buffers()
        if flags & (
            ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        ):
            self._build_topology(self.model)

    @override
    def _non_graphable_model_flags(self) -> int:
        return int(ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    @override
    def reset(
        self,
        state: State | None = None,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Clear persistent PADMM warm-start caches for all or masked worlds."""
        del state, flags
        if world_mask is None:
            self._prev_n_bnd.zero_()
            self._prev_n_lim.zero_()
            self._prev_n_con.zero_()
        else:
            norm_mask = self._normalize_reset_world_mask(world_mask)
            wp.launch(
                _reset_warmstart_masked,
                dim=self._num_worlds,
                inputs=[norm_mask],
                outputs=[self._prev_n_bnd, self._prev_n_lim, self._prev_n_con],
                device=self._device,
            )

    @override
    def observables(
        self,
        kinds: Iterable[str],
        *,
        contacts: Contacts | None = None,
        requires_grad: bool | None = None,
    ) -> SolverBase.Observables:
        with self._create_observables(kinds, contacts=contacts, requires_grad=requires_grad) as obs:
            return obs

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the simulation by one time step ``dt`` using generalized-coordinate PADMM.

        Args:
            state_in: Input simulation state.
            state_out: Output simulation state (may alias ``state_in``).
            control: Optional control inputs (uses model defaults when ``None``).
            contacts: Optional rigid contacts from :class:`~newton.CollisionPipeline`.
            dt: Time step [s].
            observables: Optional solver observables allocated by :meth:`observables`.
        """
        self.validate_observables(observables, contacts)
        self._require_unreduced_contacts(contacts)

        model = self.model
        if control is None:
            control = model.control(clone_variables=False)

        if not model.joint_count or not model.articulation_count:
            return

        dt_f = float(dt)
        inv_dt = 1.0 / dt_f
        step_in_place = state_in is state_out
        W = self._num_worlds

        body_qdd_obs = (
            observables.body_qdd
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
            else None
        )
        contact_f_obs = (
            observables.contact_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F)
            else None
        )
        residual_obs = (
            observables.solver_residual
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL)
            else None
        )

        # ------------------------------------------------------------------
        # 1. Forward kinematics & input conversions
        # ------------------------------------------------------------------
        wp.launch(
            eval_rigid_fk,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                model.articulation_end,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state_in.joint_q,
                model.joint_X_p,
                model.joint_X_c,
                self._body_X_com,
                model.joint_axis,
                model.joint_dof_dim,
            ],
            outputs=[state_in.body_q, self._body_q_com],
            device=self._device,
        )

        descendant_body_q_prev = state_in.body_q
        if step_in_place and self.descendant_free_distance_joint_indices is not None:
            wp.copy(self._body_q_prev, state_in.body_q)
            descendant_body_q_prev = self._body_q_prev

        if contact_f_obs is not None:
            wp.copy(self._body_q_obs, state_in.body_q)

        # External body forces (plus FREE/DISTANCE joint wrenches routed through body_f_ext)
        wp.copy(self._body_f_ext, state_in.body_f)
        wp.launch(
            accumulate_free_distance_joint_f_to_body_force,
            dim=model.joint_count,
            inputs=[model.joint_type, model.joint_child, model.joint_qd_start, control.joint_f],
            outputs=[self._body_f_ext],
            device=self._device,
        )
        if self.has_kinematic_bodies:
            wp.launch(
                zero_kinematic_body_forces,
                dim=model.body_count,
                inputs=[model.body_flags],
                outputs=[self._body_f_ext],
                device=self._device,
            )

        wp.launch(
            convert_free_distance_joint_qd_public_to_internal,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_qd_start,
                model.joint_X_p,
                state_in.body_q,
                model.body_com,
                state_in.joint_qd,
            ],
            outputs=[self._joint_qd_internal_in],
            device=self._device,
        )
        wp.launch(
            convert_free_distance_joint_f_public_to_internal,
            dim=model.joint_count,
            inputs=[model.joint_type, model.joint_qd_start, control.joint_f],
            outputs=[self._joint_f_internal],
            device=self._device,
        )

        # ------------------------------------------------------------------
        # 2. RNEA forward + backward pass, CRBA + Cholesky, and free velocity
        # ------------------------------------------------------------------
        self._body_f_s.zero_()
        wp.launch(
            eval_rigid_id,
            dim=model.articulation_count,
            inputs=[
                None,
                model.articulation_start,
                model.articulation_end,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state_in.joint_q,
                self._joint_qd_internal_in,
                None,
                model.joint_axis,
                model.joint_dof_dim,
                self._body_I_m,
                state_in.body_q,
                self._body_q_com,
                model.joint_X_p,
                model.body_world,
                model.gravity,
            ],
            outputs=[
                self._body_qd_fk,
                self._joint_S_s,
                self._body_solve_origin,
                self._body_I_s,
                self._body_v_s,
                self._body_f_s,
                self._body_a_s,
            ],
            device=self._device,
        )

        if body_qdd_obs is not None:
            wp.copy(body_qdd_obs, self._body_qd_fk)

        self._body_ft_s.zero_()
        wp.launch(
            eval_rnea_bias_and_implicit_pd,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                model.articulation_end,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_target_q_start,
                model.joint_dof_dim,
                state_in.joint_q,
                self._joint_qd_internal_in,
                self._joint_f_internal,
                control.joint_target_q,
                control.joint_target_qd,
                model.joint_target_ke,
                model.joint_target_kd,
                model.joint_target_mode,
                model.joint_damping,
                model.joint_stiffness,
                model.joint_rest_q,
                model.joint_armature,
                model.joint_effort_limit,
                model.body_flags,
                self._joint_S_s,
                self._body_q_com,
                self._body_solve_origin,
                self._body_f_s,
                self._body_f_ext,
                int(self._config.enable_effort_limits),
                float(self._config.effort_limit_threshold),
                dt_f,
            ],
            outputs=[self._body_ft_s, self._tau_eff, self._diag_implicit],
            device=self._device,
        )

        wp.launch_tiled(
            self._crba_cholesky_kernel,
            dim=model.articulation_count,
            block_dim=self._block_dim,
            inputs=[
                model.articulation_start,
                model.articulation_end,
                self._art_H_start,
                self._art_dof_start,
                self._art_dof_count,
                model.joint_parent,
                model.joint_child,
                model.joint_ancestor,
                model.joint_qd_start,
                self._joint_S_s,
                self._body_I_s,
                self._diag_implicit,
            ],
            outputs=[self._body_Ic_s, self._H_L, self._H_L_col, self._H_inv_diag],
            device=self._device,
        )

        wp.launch_tiled(
            self._unconstrained_vel_kernel,
            dim=model.articulation_count,
            block_dim=self._block_dim,
            inputs=[
                model.articulation_start,
                self._art_H_start,
                self._art_dof_start,
                self._art_dof_count,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.body_flags,
                self._body_qd_fk,
                self._H_L,
                self._H_L_col,
                self._H_inv_diag,
                self._tau_eff,
                self._joint_qd_internal_in,
                dt_f,
            ],
            outputs=[self._joint_qdd_free, self._joint_v_free],
            device=self._device,
        )

        # ------------------------------------------------------------------
        # 3. Constraint detection, Delassus assembly, and fused PADMM solve
        # ------------------------------------------------------------------
        has_constraints_capacity = self._max_rows_per_world > 0
        if has_constraints_capacity:
            wp.launch(
                clear_world_constraint_counts,
                dim=W,
                inputs=[],
                outputs=[self._world_n_bnd, self._world_n_lim, self._world_n_con],
                device=self._device,
            )

            if self._max_bnd_per_world > 0 and (
                self._config.enable_joint_friction or self._config.enable_effort_limits
            ):
                wp.launch(
                    detect_bounded_joint_constraints,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        model.joint_target_q_start,
                        model.joint_dof_dim,
                        self._joint_art,
                        self._art_world,
                        model.body_flags,
                        state_in.joint_q,
                        self._joint_f_internal,
                        control.joint_target_q,
                        control.joint_target_qd,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        model.joint_target_mode,
                        model.joint_friction,
                        model.joint_effort_limit,
                        int(self._config.enable_joint_friction),
                        float(self._config.joint_friction_threshold),
                        int(self._config.enable_effort_limits),
                        float(self._config.effort_limit_threshold),
                        dt_f,
                        self._max_bnd_per_world,
                    ],
                    outputs=[
                        self._world_n_bnd,
                        self._bnd_dof,
                        self._bnd_art,
                        self._bnd_lower,
                        self._bnd_upper,
                        self._bnd_compliance,
                        self._bnd_bias,
                        self._bnd_key,
                    ],
                    device=self._device,
                )

            if self._max_lim_per_world > 0 and self._config.enable_joint_limits:
                wp.launch(
                    detect_joint_limits,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        self._joint_art,
                        self._art_world,
                        model.body_flags,
                        state_in.joint_q,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        model.joint_limit_kd,
                        self._stab_struct,
                        inv_dt,
                        self._max_lim_per_world,
                    ],
                    outputs=[
                        self._world_n_lim,
                        self._lim_dof,
                        self._lim_art,
                        self._lim_side,
                        self._lim_bias,
                        self._lim_compliance,
                        self._lim_key,
                    ],
                    device=self._device,
                )

            if contacts is not None and contacts.rigid_contact_max > 0 and self._max_con_per_world > 0:
                wp.launch(
                    self._extract_contacts_kernel,
                    dim=contacts.rigid_contact_max,
                    inputs=[
                        W,
                        self._max_con_per_world,
                        dt_f,
                        inv_dt,
                        self._stab_struct,
                        model.shape_body,
                        model.shape_world,
                        model.shape_margin,
                        model.shape_material_mu,
                        model.shape_material_restitution,
                        model.shape_material_ke,
                        model.shape_material_kd,
                        model.shape_material_friction_mode,
                        model.body_flags,
                        model.body_com,
                        self._body_art,
                        state_in.body_q,
                        self._body_qd_fk,
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        contacts.rigid_contact_point0,
                        contacts.rigid_contact_point1,
                        contacts.rigid_contact_offset0,
                        contacts.rigid_contact_offset1,
                        contacts.rigid_contact_normal,
                        contacts.rigid_contact_margin0,
                        contacts.rigid_contact_margin1,
                        contacts.rigid_contact_stiffness,
                        contacts.rigid_contact_damping,
                        contacts.rigid_contact_surface_velocity,
                    ],
                    outputs=[
                        self._world_n_con,
                        self._con_body_a,
                        self._con_body_b,
                        self._con_art_a,
                        self._con_art_b,
                        self._con_pos_a,
                        self._con_pos_b,
                        self._con_t1,
                        self._con_t2,
                        self._con_n,
                        self._con_mu,
                        self._con_eps,
                        self._con_bias_n,
                        self._con_compliance_n,
                        self._con_surf_vel,
                        self._con_pair_key,
                        self._con_newton_idx,
                        self._con_swapped,
                    ],
                    device=self._device,
                )

            wp.launch(
                build_constraint_W_and_rhs,
                dim=(W, self._max_rows_per_world),
                inputs=[
                    self._max_rows_per_world,
                    max(self._max_art_dofs, 1),
                    int(self._has_multi_art),
                    self._max_bnd_per_world,
                    self._max_lim_per_world,
                    self._max_con_per_world,
                    self._world_n_bnd,
                    self._world_n_lim,
                    self._world_n_con,
                    self._art_H_start,
                    self._art_dof_start,
                    self._art_dof_count,
                    model.joint_ancestor,
                    model.joint_qd_start,
                    self._body_joint,
                    self._joint_S_s,
                    self._body_solve_origin,
                    self._H_L,
                    self._joint_qd_internal_in,
                    self._joint_v_free,
                    self._bnd_dof,
                    self._bnd_art,
                    self._bnd_lower,
                    self._bnd_upper,
                    self._bnd_compliance,
                    self._bnd_bias,
                    self._lim_dof,
                    self._lim_art,
                    self._lim_side,
                    self._lim_bias,
                    self._lim_compliance,
                    self._con_body_a,
                    self._con_body_b,
                    self._con_art_a,
                    self._con_art_b,
                    self._con_pos_a,
                    self._con_pos_b,
                    self._con_t1,
                    self._con_t2,
                    self._con_n,
                    self._con_eps,
                    self._con_bias_n,
                    self._con_compliance_n,
                    self._con_surf_vel,
                ],
                outputs=[
                    self._world_dim,
                    self._row_art0,
                    self._row_art1,
                    self._row_min_dof0,
                    self._row_min_dof1,
                    self._row_W0,
                    self._row_W1,
                    self._row_vf,
                    self._row_compliance,
                    self._row_bound_lower,
                    self._row_bound_upper,
                ],
                device=self._device,
            )

            if self._config.padmm.warmstart and self._max_entities_per_world > 0:
                pos_tol = float(self._config.padmm.warmstart_position_tolerance)
                wp.launch(
                    warmstart_constraints,
                    dim=(W, self._max_entities_per_world),
                    inputs=[
                        self._max_bnd_per_world,
                        self._max_lim_per_world,
                        self._max_con_per_world,
                        pos_tol * pos_tol,
                        float(self._config.padmm.warmstart_scale),
                        self._world_n_bnd,
                        self._world_n_lim,
                        self._world_n_con,
                        self._bnd_key,
                        self._lim_key,
                        self._con_pair_key,
                        self._con_pos_b,
                        self._con_t1,
                        self._con_t2,
                        self._con_n,
                        self._prev_n_bnd,
                        self._prev_bnd_key,
                        self._prev_bnd_lam,
                        self._prev_bnd_vel,
                        self._prev_n_lim,
                        self._prev_lim_key,
                        self._prev_lim_lam,
                        self._prev_lim_vel,
                        self._prev_n_con,
                        self._prev_con_key,
                        self._prev_con_pos,
                        self._prev_con_f_world,
                        self._prev_con_v_world,
                    ],
                    outputs=[self._init_lam, self._init_vel],
                    device=self._device,
                )
            else:
                self._init_lam.zero_()
                self._init_vel.zero_()

            wp.launch_tiled(
                self._assemble_cholesky_kernel,
                dim=W,
                block_dim=self._block_dim,
                inputs=[
                    self._max_rows_per_world,
                    max(self._max_art_dofs, 1),
                    self._max_bnd_per_world,
                    self._max_lim_per_world,
                    self._max_con_per_world,
                    self._padmm_struct,
                    self._world_n_bnd,
                    self._world_n_lim,
                    self._world_n_con,
                    self._world_dim,
                    self._art_dof_count,
                    self._row_art0,
                    self._row_art1,
                    self._row_min_dof0,
                    self._row_min_dof1,
                    self._row_W0,
                    self._row_W1,
                    self._row_compliance,
                    self._con_mu,
                    self._row_vf,
                    self._row_bound_lower,
                    self._row_bound_upper,
                    self._init_lam,
                    self._init_vel,
                ],
                outputs=[self._G_col, self._L_mat, self._padmm_work],
                device=self._device,
            )

            wp.launch_tiled(
                self._solve_padmm_kernel,
                dim=W,
                block_dim=self._block_dim,
                inputs=[
                    self._max_bnd_per_world,
                    self._max_lim_per_world,
                    self._max_con_per_world,
                    self._padmm_struct,
                    self._world_n_bnd,
                    self._world_n_lim,
                    self._world_n_con,
                    self._world_dim,
                    self._con_mu,
                    self._G_col,
                    self._L_mat,
                    self._padmm_work,
                ],
                outputs=[self._sol_lam, self._sol_vel, self._status],
                device=self._device,
            )

            if self._config.padmm.warmstart and self._max_entities_per_world > 0:
                wp.launch(
                    update_warmstart_cache,
                    dim=(W, self._max_entities_per_world),
                    inputs=[
                        self._max_bnd_per_world,
                        self._max_lim_per_world,
                        self._max_con_per_world,
                        self._world_n_bnd,
                        self._world_n_lim,
                        self._world_n_con,
                        self._bnd_key,
                        self._lim_key,
                        self._con_pair_key,
                        self._con_pos_b,
                        self._con_t1,
                        self._con_t2,
                        self._con_n,
                        self._sol_lam,
                        self._sol_vel,
                    ],
                    outputs=[
                        self._prev_n_bnd,
                        self._prev_bnd_key,
                        self._prev_bnd_lam,
                        self._prev_bnd_vel,
                        self._prev_n_lim,
                        self._prev_lim_key,
                        self._prev_lim_lam,
                        self._prev_lim_vel,
                        self._prev_n_con,
                        self._prev_con_key,
                        self._prev_con_pos,
                        self._prev_con_f_world,
                        self._prev_con_v_world,
                    ],
                    device=self._device,
                )

            # Accumulate u_a = L_a^{-1} (J_c^T lambda) and solve for qdd = qdd_free + L_a^{-T} u_a / dt
            wp.launch(
                accumulate_constraint_impulses,
                dim=(model.articulation_count, max(self._max_art_dofs, 1)),
                inputs=[
                    self._max_rows_per_world,
                    max(self._max_art_dofs, 1),
                    int(self._has_multi_art),
                    self._art_world,
                    self._art_dof_start,
                    self._art_dof_count,
                    self._world_dim,
                    self._row_art0,
                    self._row_art1,
                    self._row_min_dof0,
                    self._row_min_dof1,
                    self._row_W0,
                    self._row_W1,
                    self._sol_lam,
                ],
                outputs=[self._u_constraint],
                device=self._device,
            )

            wp.launch_tiled(
                self._apply_impulse_kernel,
                dim=model.articulation_count,
                block_dim=self._block_dim,
                inputs=[
                    self._art_H_start,
                    self._art_dof_start,
                    self._art_dof_count,
                    self._H_L,
                    self._H_inv_diag,
                    self._u_constraint,
                    self._joint_qdd_free,
                    inv_dt,
                ],
                outputs=[self._joint_qdd],
                device=self._device,
            )
        else:
            wp.copy(self._joint_qdd, self._joint_qdd_free)

        if self.has_kinematic_joints:
            wp.launch(
                zero_kinematic_joint_qdd,
                dim=model.joint_count,
                inputs=[model.joint_child, model.body_flags, model.joint_qd_start],
                outputs=[self._joint_qdd],
                device=self._device,
            )

        # ------------------------------------------------------------------
        # 4. Integrate generalized state and reconstruct public maximal state
        # ------------------------------------------------------------------
        wp.launch(
            integrate_generalized_joints,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.joint_X_c,
                model.body_com,
                state_in.joint_q,
                self._joint_qd_internal_in,
                self._joint_qdd,
                dt_f,
            ],
            outputs=[state_out.joint_q, self._joint_qd_internal_out],
            device=self._device,
        )

        if self.has_kinematic_joints:
            wp.launch(
                copy_kinematic_joint_state,
                dim=model.joint_count,
                inputs=[
                    model.joint_child,
                    model.body_flags,
                    model.joint_q_start,
                    model.joint_qd_start,
                    state_in.joint_q,
                    self._joint_qd_internal_in,
                ],
                outputs=[state_out.joint_q, self._joint_qd_internal_out],
                device=self._device,
            )

        eval_fk_with_velocity_conversion(model, state_out.joint_q, self._joint_qd_internal_out, state_out)

        if self.descendant_free_distance_joint_indices is not None:
            wp.launch(
                correct_free_distance_body_pose_from_world_twist,
                dim=len(self.descendant_free_distance_joint_indices),
                inputs=[
                    self.descendant_free_distance_joint_indices,
                    model.joint_child,
                    model.body_com,
                    descendant_body_q_prev,
                    state_out.body_qd,
                    state_out.body_q,
                    dt_f,
                ],
                device=self._device,
            )
            wp.launch(
                reconstruct_free_distance_joint_q_from_body_pose,
                dim=len(self.descendant_free_distance_joint_indices),
                inputs=[
                    self.descendant_free_distance_joint_indices,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_q_start,
                    model.joint_X_p,
                    model.joint_X_c,
                    state_out.body_q,
                ],
                outputs=[state_out.joint_q],
                device=self._device,
            )
            eval_fk_with_velocity_conversion_from_joint_starts(
                model,
                self.descendant_free_distance_articulation_indices,
                self.descendant_free_distance_refresh_joint_starts,
                state_out.joint_q,
                self._joint_qd_internal_out,
                state_out,
            )

        wp.launch(
            convert_free_distance_joint_qd_internal_to_public,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_qd_start,
                model.joint_X_p,
                state_out.body_q,
                model.body_com,
                self._joint_qd_internal_out,
            ],
            outputs=[state_out.joint_qd],
            device=self._device,
        )

        # ------------------------------------------------------------------
        # 5. Populate requested solver observables
        # ------------------------------------------------------------------
        if residual_obs is not None:
            wp.launch(
                write_world_residual,
                dim=W,
                inputs=[self._padmm_struct, self._status],
                outputs=[residual_obs],
                device=self._device,
            )

        if body_qdd_obs is not None:
            wp.launch(
                compute_body_acceleration,
                dim=model.body_count,
                inputs=[body_qdd_obs, state_out.body_qd, inv_dt],
                outputs=[body_qdd_obs],
                device=self._device,
            )

        if contact_f_obs is not None:
            contact_f_obs.zero_()
            if contacts is not None and self._max_con_per_world > 0:
                wp.launch(
                    populate_contact_forces_observable,
                    dim=(W, self._max_con_per_world),
                    inputs=[
                        self._max_bnd_per_world,
                        self._max_lim_per_world,
                        self._max_con_per_world,
                        inv_dt,
                        self._world_n_bnd,
                        self._world_n_lim,
                        self._world_n_con,
                        self._con_t1,
                        self._con_t2,
                        self._con_n,
                        self._con_newton_idx,
                        self._con_swapped,
                        self._sol_lam,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_point0,
                        model.shape_body,
                        model.body_com,
                        self._body_q_obs,
                    ],
                    outputs=[contact_f_obs],
                    device=self._device,
                )
