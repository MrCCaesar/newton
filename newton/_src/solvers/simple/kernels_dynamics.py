# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multibody dynamics kernels for :class:`~newton.solvers.SolverSimple`.

Implements Featherstone's Composite Rigid Body Algorithm (CRBA) in O(N * d),
implicit joint dynamics (armature, passive spring-damper, implicit PD),
warp-parallel Cholesky factorization of the generalized inertia matrix,
unconstrained free-velocity solves, and post-constraint impulse updates.
"""

from __future__ import annotations

import functools

import warp as wp

from ...sim import BodyFlags, JointTargetMode, JointType

__all__ = [
    "compute_body_acceleration",
    "eval_rnea_bias_and_implicit_pd",
    "make_apply_constraint_impulse_kernel",
    "make_crba_and_cholesky_kernel",
    "make_unconstrained_free_velocity_kernel",
]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_KINEMATIC_ARMATURE = wp.constant(wp.float32(1.0e10))
_CHOLESKY_MIN_PIVOT = wp.constant(wp.float32(1.0e-12))


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    __syncthreads();
    #endif
    """
)
def _block_sync(): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    __syncwarp();
    #endif
    """
)
def _warp_sync(): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, v, 0, 32);
    #else
    return v;
    #endif
    """
)
def _warp_broadcast_f32(v: wp.float32) -> wp.float32: ...


@wp.func
def _clamp_effort(val: wp.float32, limit: wp.float32) -> wp.float32:
    if limit > 0.0 and wp.isfinite(limit):
        return wp.clamp(val, -limit, limit)
    return val


@wp.kernel
def eval_rnea_bias_and_implicit_pd(
    articulation_start: wp.array[wp.int32],
    articulation_end: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_target_q_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    joint_f: wp.array[wp.float32],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    joint_target_mode: wp.array[wp.int32],
    joint_damping: wp.array[wp.float32],
    joint_stiffness: wp.array[wp.float32],
    joint_rest_q: wp.array[wp.float32],
    joint_armature: wp.array[wp.float32],
    joint_effort_limit: wp.array[wp.float32],
    body_flags: wp.array[wp.int32],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q_com: wp.array[wp.transform],
    body_solve_origin: wp.array[wp.vec3],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    enable_effort_limits: wp.int32,
    effort_limit_threshold: wp.float32,
    dt: wp.float32,
    # outputs
    body_ft_s: wp.array[wp.spatial_vector],
    tau_eff: wp.array[wp.float32],
    diag_implicit: wp.array[wp.float32],
):
    """RNEA backward pass computing generalized bias forces and diagonal implicit inertia."""
    art = wp.tid()
    start = articulation_start[art]
    end = articulation_end[art]
    count = end - start

    for offset in range(count):
        i = end - offset - 1
        jtype = joint_type[i]
        parent = joint_parent[i]
        child = joint_child[i]
        dof_start = joint_qd_start[i]
        coord_start = joint_q_start[i]
        target_q_start = joint_target_q_start[i]
        lin_axis_count = joint_dof_dim[i, 0]
        ang_axis_count = joint_dof_dim[i, 1]

        # Shift external wrench (world frame at COM) to the articulation solve origin
        f_b_s = body_fb_s[child]
        f_t_s = body_ft_s[child]
        f_ext_public = body_f_ext[child]
        force = wp.spatial_top(f_ext_public)
        torque_com = wp.spatial_bottom(f_ext_public)
        x_com_s = wp.transform_get_translation(body_q_com[child]) - body_solve_origin[child]
        f_ext = -wp.spatial_vector(force, torque_com + wp.cross(x_com_s, force))
        f_s = f_b_s + f_t_s + f_ext

        is_kinematic = (body_flags[child] & BodyFlags.KINEMATIC) != 0

        if jtype == JointType.FREE or jtype == JointType.DISTANCE:
            for k in range(6):
                d = dof_start + k
                tau_eff[d] = -wp.dot(joint_S_s[d], f_s) + joint_f[d]
                diag_implicit[d] = _KINEMATIC_ARMATURE if is_kinematic else joint_armature[d]
        elif jtype == JointType.BALL:
            for k in range(3):
                d = dof_start + k
                b = joint_damping[d]
                qd = joint_qd[d]
                a = _KINEMATIC_ARMATURE if is_kinematic else joint_armature[d]
                diag_implicit[d] = a + dt * b
                tau_eff[d] = -wp.dot(joint_S_s[d], f_s) + joint_f[d] - b * qd
        elif jtype == JointType.PRISMATIC or jtype == JointType.REVOLUTE or jtype == JointType.D6:
            axis_count = lin_axis_count + ang_axis_count
            for k in range(axis_count):
                d = dof_start + k
                c = coord_start + k
                q = joint_q[c]
                qd = joint_qd[d]
                a = _KINEMATIC_ARMATURE if is_kinematic else joint_armature[d]
                b = joint_damping[d]
                ks = joint_stiffness[d]
                q_rest = joint_rest_q[c]

                mode = joint_target_mode[d]
                kp = joint_target_ke[d]
                kd = joint_target_kd[d]
                tau_max = joint_effort_limit[d]
                jf = joint_f[d]

                # Passive spring-damper (always implicit)
                diag_d = a + dt * b + dt * dt * ks
                tau_d = -wp.dot(joint_S_s[d], f_s) + ks * (q_rest - q - dt * qd) - b * qd

                has_pd_mode = (
                    mode == JointTargetMode.POSITION
                    or mode == JointTargetMode.VELOCITY
                    or mode == JointTargetMode.POSITION_VELOCITY
                )
                kp_eff = wp.float32(0.0)
                kd_eff = wp.float32(0.0)
                if mode == JointTargetMode.POSITION or mode == JointTargetMode.POSITION_VELOCITY:
                    kp_eff = kp
                    kd_eff = kd
                elif mode == JointTargetMode.VELOCITY:
                    kd_eff = kd

                has_active_pd = has_pd_mode and (kp_eff > 0.0 or kd_eff > 0.0)
                is_effort_bounded = (
                    enable_effort_limits != 0
                    and has_active_pd
                    and tau_max > 0.0
                    and tau_max < effort_limit_threshold
                    and not is_kinematic
                )

                if is_effort_bounded:
                    pass
                elif has_active_pd:
                    diag_d += dt * kd_eff + dt * dt * kp_eff
                    if mode == JointTargetMode.POSITION:
                        q_tgt = joint_target_q[target_q_start + k]
                        tau_d += jf + kp_eff * (q_tgt - q - dt * qd) - kd_eff * qd
                    elif mode == JointTargetMode.VELOCITY:
                        qd_tgt = joint_target_qd[d]
                        tau_d += jf + kd_eff * (qd_tgt - qd)
                    else:
                        q_tgt = joint_target_q[target_q_start + k]
                        qd_tgt = joint_target_qd[d]
                        tau_d += jf + kp_eff * (q_tgt - q - dt * qd) + kd_eff * (qd_tgt - qd)
                else:
                    tau_d += _clamp_effort(jf, tau_max)

                diag_implicit[d] = diag_d
                tau_eff[d] = tau_d

        if parent >= 0:
            body_ft_s[parent] = body_ft_s[parent] + f_s


@functools.cache
def make_crba_and_cholesky_kernel(block_dim: int):
    """Build a warp-parallel CRBA + Cholesky factorization kernel (one warp/block per articulation).

    Writes both row-major ``H_L`` and column-major ``H_L_col`` lower-triangular factors
    plus ``H_inv_diag`` so all downstream forward and backward triangular solves are
    100% coalesced with zero reductions.
    """
    _B = int(block_dim)
    _SINGLE_WARP = _B == 32

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _crba_and_cholesky(
        articulation_start: wp.array[wp.int32],
        articulation_end: wp.array[wp.int32],
        articulation_H_start: wp.array[wp.int32],
        articulation_dof_start: wp.array[wp.int32],
        articulation_dof_count: wp.array[wp.int32],
        joint_parent: wp.array[wp.int32],
        joint_child: wp.array[wp.int32],
        joint_ancestor: wp.array[wp.int32],
        joint_qd_start: wp.array[wp.int32],
        joint_S_s: wp.array[wp.spatial_vector],
        body_I_s: wp.array[wp.spatial_matrix],
        diag_implicit: wp.array[wp.float32],
        # scratch & outputs
        body_Ic_s: wp.array[wp.spatial_matrix],
        H_L: wp.array[wp.float32],
        H_L_col: wp.array[wp.float32],
        H_inv_diag: wp.array[wp.float32],
    ):
        art, tid = wp.tid()
        start = articulation_start[art]
        end = articulation_end[art]
        n_joints = end - start
        n_dofs = articulation_dof_count[art]
        if n_dofs <= 0:
            return

        art_dof0 = articulation_dof_start[art]
        H_off = articulation_H_start[art]

        # 1. Parallel zero of H_L_col and copy body_I_s -> body_Ic_s
        total_sq = n_dofs * n_dofs
        for idx in range(tid, total_sq, _B):
            H_L_col[H_off + idx] = 0.0
        for offset in range(tid, n_joints, _B):
            child = joint_child[start + offset]
            body_Ic_s[child] = body_I_s[child]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # 2. Composite spatial inertia accumulation (leaves to root on lane 0: O(N) matrix adds)
        if tid == 0:
            for offset in range(n_joints):
                i = end - offset - 1
                parent = joint_parent[i]
                if parent >= 0:
                    body_Ic_s[parent] = body_Ic_s[parent] + body_Ic_s[joint_child[i]]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # 3. Parallel CRBA force-subspace projection over joints (one joint per thread stride)
        for offset in range(tid, n_joints, _B):
            i = start + offset
            Ic = body_Ic_s[joint_child[i]]
            dof_i0 = joint_qd_start[i]
            dof_i1 = joint_qd_start[i + 1]
            for d in range(dof_i0, dof_i1):
                d_loc = d - art_dof0
                F = Ic * joint_S_s[d]
                for d2 in range(dof_i0, d + 1):
                    d2_loc = d2 - art_dof0
                    H_L_col[H_off + d2_loc * n_dofs + d_loc] = wp.dot(joint_S_s[d2], F)
                ancestor = joint_ancestor[i]
                while ancestor != -1:
                    ancestor_d0 = joint_qd_start[ancestor]
                    ancestor_d1 = joint_qd_start[ancestor + 1]
                    for d2 in range(ancestor_d0, ancestor_d1):
                        d2_loc = d2 - art_dof0
                        val = wp.dot(joint_S_s[d2], F)
                        if d_loc >= d2_loc:
                            H_L_col[H_off + d2_loc * n_dofs + d_loc] = val
                        else:
                            H_L_col[H_off + d_loc * n_dofs + d2_loc] = val
                    ancestor = joint_ancestor[ancestor]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # 4. Add diagonal implicit terms
        for i in range(tid, n_dofs, _B):
            H_L_col[H_off + i * n_dofs + i] += diag_implicit[art_dof0 + i]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # 5. Parallel left-looking column-major Cholesky factorization, mirroring into row-major H_L
        for j in range(n_dofs):
            j_off = H_off + j * n_dofs
            for i in range(j + tid, n_dofs, _B):
                s = H_L_col[j_off + i]
                for k in range(j):
                    k_off = H_off + k * n_dofs
                    s -= H_L_col[k_off + i] * H_L_col[k_off + j]
                H_L_col[j_off + i] = s
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            else:
                _block_sync()

            inv_d = wp.float32(0.0)
            if tid == 0:
                diag = wp.sqrt(wp.max(H_L_col[j_off + j], _CHOLESKY_MIN_PIVOT))
                inv_d = 1.0 / diag
                H_L_col[j_off + j] = diag
                H_L[H_off + j * n_dofs + j] = diag
                H_inv_diag[art_dof0 + j] = inv_d
            if wp.static(_SINGLE_WARP):
                inv_d = _warp_broadcast_f32(inv_d)
            else:
                _block_sync()
                inv_d = H_inv_diag[art_dof0 + j]

            for i in range(j + 1 + tid, n_dofs, _B):
                val = H_L_col[j_off + i] * inv_d
                H_L_col[j_off + i] = val
                H_L[H_off + i * n_dofs + j] = val
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            else:
                _block_sync()

    return _crba_and_cholesky


@functools.cache
def make_unconstrained_free_velocity_kernel(block_dim: int):
    """Build a warp-parallel triangular solve for ``H_tilde * qdd_free = tau_eff``."""
    _B = int(block_dim)
    _SINGLE_WARP = _B == 32

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _eval_unconstrained_free_velocity(
        articulation_start: wp.array[wp.int32],
        articulation_H_start: wp.array[wp.int32],
        articulation_dof_start: wp.array[wp.int32],
        articulation_dof_count: wp.array[wp.int32],
        joint_type: wp.array[wp.int32],
        joint_parent: wp.array[wp.int32],
        joint_child: wp.array[wp.int32],
        joint_X_p: wp.array[wp.transform],
        body_flags: wp.array[wp.int32],
        body_qd_fk: wp.array[wp.spatial_vector],
        H_L: wp.array[wp.float32],
        H_L_col: wp.array[wp.float32],
        H_inv_diag: wp.array[wp.float32],
        tau_eff: wp.array[wp.float32],
        joint_qd_in: wp.array[wp.float32],
        dt: wp.float32,
        # outputs
        joint_qdd_free: wp.array[wp.float32],
        joint_v_free: wp.array[wp.float32],
    ):
        art, tid = wp.tid()
        n_dofs = articulation_dof_count[art]
        if n_dofs <= 0:
            return

        dof0 = articulation_dof_start[art]
        H_off = articulation_H_start[art]

        for i in range(tid, n_dofs, _B):
            joint_qdd_free[dof0 + i] = tau_eff[dof0 + i]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # Forward solve L * y = tau_eff using column-major H_L_col (zero reductions)
        for j in range(n_dofs):
            yj = wp.float32(0.0)
            if tid == 0:
                yj = joint_qdd_free[dof0 + j] * H_inv_diag[dof0 + j]
                joint_qdd_free[dof0 + j] = yj
            if wp.static(_SINGLE_WARP):
                yj = _warp_broadcast_f32(yj)
            else:
                _block_sync()
                yj = joint_qdd_free[dof0 + j]
            j_off = H_off + j * n_dofs
            for i in range(j + 1 + tid, n_dofs, _B):
                joint_qdd_free[dof0 + i] -= H_L_col[j_off + i] * yj
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            else:
                _block_sync()

        # Backward solve L^T * qdd_free = y using row-major H_L (zero reductions)
        for j_rev in range(n_dofs):
            j = n_dofs - 1 - j_rev
            xj = wp.float32(0.0)
            if tid == 0:
                xj = joint_qdd_free[dof0 + j] * H_inv_diag[dof0 + j]
                joint_qdd_free[dof0 + j] = xj
            if wp.static(_SINGLE_WARP):
                xj = _warp_broadcast_f32(xj)
            else:
                _block_sync()
                xj = joint_qdd_free[dof0 + j]
            j_off = H_off + j * n_dofs
            for k in range(tid, j, _B):
                joint_qdd_free[dof0 + k] -= H_L[j_off + k] * xj
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            else:
                _block_sync()

        for i in range(tid, n_dofs, _B):
            joint_v_free[dof0 + i] = joint_qd_in[dof0 + i] + dt * joint_qdd_free[dof0 + i]

        if tid == 0:
            root = articulation_start[art]
            root_type = joint_type[root]
            if (root_type == JointType.FREE or root_type == JointType.DISTANCE) and joint_parent[root] < 0:
                child = joint_child[root]
                if (body_flags[child] & BodyFlags.KINEMATIC) == 0:
                    qd_root = body_qd_fk[child]
                    v_com = wp.spatial_top(qd_root)
                    omega = wp.spatial_bottom(qd_root)
                    q_p = wp.transform_get_rotation(joint_X_p[root])
                    transport = wp.quat_rotate_inv(q_p, wp.cross(omega, v_com) * dt)
                    joint_v_free[dof0 + 0] += transport[0]
                    joint_v_free[dof0 + 1] += transport[1]
                    joint_v_free[dof0 + 2] += transport[2]

    return _eval_unconstrained_free_velocity


@functools.cache
def make_apply_constraint_impulse_kernel(block_dim: int):
    """Build a warp-parallel backward triangular solve ``L^T * dv_c = u_constraint``."""
    _B = int(block_dim)
    _SINGLE_WARP = _B == 32

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _apply_constraint_impulse_to_qdd(
        articulation_H_start: wp.array[wp.int32],
        articulation_dof_start: wp.array[wp.int32],
        articulation_dof_count: wp.array[wp.int32],
        H_L: wp.array[wp.float32],
        H_inv_diag: wp.array[wp.float32],
        u_constraint: wp.array[wp.float32],
        joint_qdd_free: wp.array[wp.float32],
        inv_dt: wp.float32,
        # outputs
        joint_qdd_out: wp.array[wp.float32],
    ):
        art, tid = wp.tid()
        n_dofs = articulation_dof_count[art]
        if n_dofs <= 0:
            return

        dof0 = articulation_dof_start[art]
        H_off = articulation_H_start[art]

        for i in range(tid, n_dofs, _B):
            joint_qdd_out[dof0 + i] = u_constraint[dof0 + i]
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        else:
            _block_sync()

        # Backward solve L^T * dv_c = u_constraint using row-major H_L (zero reductions)
        for j_rev in range(n_dofs):
            j = n_dofs - 1 - j_rev
            xj = wp.float32(0.0)
            if tid == 0:
                xj = joint_qdd_out[dof0 + j] * H_inv_diag[dof0 + j]
                joint_qdd_out[dof0 + j] = xj
            if wp.static(_SINGLE_WARP):
                xj = _warp_broadcast_f32(xj)
            else:
                _block_sync()
                xj = joint_qdd_out[dof0 + j]
            j_off = H_off + j * n_dofs
            for k in range(tid, j, _B):
                joint_qdd_out[dof0 + k] -= H_L[j_off + k] * xj
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            else:
                _block_sync()

        for i in range(tid, n_dofs, _B):
            joint_qdd_out[dof0 + i] = joint_qdd_free[dof0 + i] + joint_qdd_out[dof0 + i] * inv_dt

    return _apply_constraint_impulse_to_qdd


@wp.kernel
def compute_body_acceleration(
    body_qd_in: wp.array[wp.spatial_vector],
    body_qd_out: wp.array[wp.spatial_vector],
    inv_dt: wp.float32,
    body_qdd: wp.array[wp.spatial_vector],
):
    """Compute discrete step-average body COM acceleration ``(qd_out - qd_in) / dt``."""
    tid = wp.tid()
    body_qdd[tid] = (body_qd_out[tid] - body_qd_in[tid]) * inv_dt
