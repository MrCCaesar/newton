# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Constraint detection, Jacobian projection, Delassus assembly, and warm-start kernels
for :class:`~newton.solvers.SolverSimple`.
"""

from __future__ import annotations

import functools
from typing import Literal

import warp as wp

from ...sim import BodyFlags, JointTargetMode, JointType, ShapeFrictionMode
from ...sim.contacts import contact_surface_point, contact_surface_separation
from ..solver import contact_friction_mode
from .types import FLOAT32_EPS, SimpleStabilizationStruct

__all__ = [
    "accumulate_constraint_impulses",
    "build_constraint_W_and_rhs",
    "clear_world_constraint_counts",
    "detect_bounded_joint_constraints",
    "detect_joint_limits",
    "make_extract_contacts_kernel",
    "populate_contact_forces_observable",
    "update_warmstart_cache",
    "warmstart_constraints",
]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_JOINT_LIMIT_INF = wp.constant(wp.float32(1.0e5))
_UNREACHABLE_SPEED_SCALE = wp.constant(wp.float32(1.5))
_UNREACHABLE_SPEED_MARGIN = wp.constant(wp.float32(0.05))


@wp.func
def _safe_div(num: wp.float32, den: wp.float32) -> wp.float32:
    if wp.abs(den) > FLOAT32_EPS:
        return num / den
    return wp.float32(0.0)


@wp.func
def _make_contact_tangents(n: wp.vec3f) -> tuple[wp.vec3f, wp.vec3f]:
    """Build orthonormal tangent vectors (t1, t2) completing right-handed frame [t1, t2, n].

    Uses Duff et al. (2017) branchless orthonormal basis construction.
    """
    sign = wp.where(n[2] >= 0.0, wp.float32(1.0), wp.float32(-1.0))
    a = -1.0 / (sign + n[2])
    b = n[0] * n[1] * a
    t1 = wp.vec3f(1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0])
    t2 = wp.vec3f(b, sign + n[1] * n[1] * a, -n[1])
    return t1, t2


@wp.func
def _pack_shape_pair_key(shape_a: wp.int32, shape_b: wp.int32) -> wp.int64:
    """Pack two shape indices into a deterministic 64-bit key."""
    return (wp.int64(shape_a + 1) << wp.int64(32)) | wp.int64(shape_b + 1)


@wp.func
def _constraint_recovery_params(
    stiffness: wp.float32,
    damping: wp.float32,
    recovery_time: wp.float32,
    inv_dt: wp.float32,
    legacy_fraction: wp.float32,
) -> tuple[wp.float32, wp.float32]:
    """Return positional recovery coefficient and impulse-space compliance."""
    coefficient = legacy_fraction * inv_dt
    compliance = wp.float32(0.0)
    dt = 1.0 / inv_dt
    if recovery_time >= 0.0:
        coefficient = 1.0 / (dt + recovery_time)
    if stiffness > 0.0 and wp.isfinite(stiffness):
        time = recovery_time
        if time < 0.0:
            time = wp.max(damping, 0.0) / stiffness
        coefficient = 1.0 / (dt + time)
        compliance = coefficient * inv_dt / stiffness
    return coefficient, compliance


@wp.kernel
def clear_world_constraint_counts(
    world_n_bnd: wp.array[wp.int32],
    world_n_lim: wp.array[wp.int32],
    world_n_con: wp.array[wp.int32],
):
    """Zero per-world active constraint counters."""
    w = wp.tid()
    world_n_bnd[w] = 0
    world_n_lim[w] = 0
    world_n_con[w] = 0


@wp.kernel
def detect_bounded_joint_constraints(
    joint_type: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_target_q_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_art: wp.array[wp.int32],
    art_world: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_f: wp.array[wp.float32],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    joint_target_mode: wp.array[wp.int32],
    joint_friction: wp.array[wp.float32],
    joint_effort_limit: wp.array[wp.float32],
    enable_joint_friction: wp.int32,
    joint_friction_threshold: wp.float32,
    enable_effort_limits: wp.int32,
    effort_limit_threshold: wp.float32,
    dt: wp.float32,
    max_bnd_per_world: wp.int32,
    # outputs
    world_n_bnd: wp.array[wp.int32],
    bnd_dof: wp.array2d[wp.int32],
    bnd_art: wp.array2d[wp.int32],
    bnd_lower: wp.array2d[wp.float32],
    bnd_upper: wp.array2d[wp.float32],
    bnd_compliance: wp.array2d[wp.float32],
    bnd_bias: wp.array2d[wp.float32],
    bnd_key: wp.array2d[wp.int32],
):
    """Detect active box-bounded joint constraints (Coulomb friction and effort-limited implicit PD)."""
    j = wp.tid()
    art = joint_art[j]
    if art < 0:
        return
    child = joint_child[j]
    if (body_flags[child] & BodyFlags.KINEMATIC) != 0:
        return

    jtype = joint_type[j]
    if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
        return

    w = art_world[art]
    dof_start = joint_qd_start[j]
    coord_start = joint_q_start[j]
    target_q_start = joint_target_q_start[j]
    axis_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]

    for k in range(axis_count):
        d = dof_start + k

        # 1) Joint Coulomb dry friction
        if enable_joint_friction != 0:
            fric = joint_friction[d]
            if fric >= joint_friction_threshold and wp.isfinite(fric):
                slot = wp.atomic_add(world_n_bnd, w, 1)
                if slot < max_bnd_per_world:
                    bound = dt * fric
                    bnd_dof[w, slot] = d
                    bnd_art[w, slot] = art
                    bnd_lower[w, slot] = -bound
                    bnd_upper[w, slot] = bound
                    bnd_compliance[w, slot] = 0.0
                    bnd_bias[w, slot] = 0.0
                    bnd_key[w, slot] = 2 * d

        # 2) Effort-limited implicit PD actuator
        if enable_effort_limits != 0:
            mode = joint_target_mode[d]
            tau_max = joint_effort_limit[d]
            if tau_max > 0.0 and tau_max < effort_limit_threshold:
                kp_eff = wp.float32(0.0)
                kd_eff = wp.float32(0.0)
                if mode == JointTargetMode.POSITION or mode == JointTargetMode.POSITION_VELOCITY:
                    kp_eff = joint_target_ke[d]
                    kd_eff = joint_target_kd[d]
                elif mode == JointTargetMode.VELOCITY:
                    kd_eff = joint_target_kd[d]

                if kp_eff > 0.0 or kd_eff > 0.0:
                    slot = wp.atomic_add(world_n_bnd, w, 1)
                    if slot < max_bnd_per_world:
                        m_a = wp.max(dt * kd_eff + dt * dt * kp_eff, wp.float32(1.0e-8))
                        tau_tot = joint_f[d]
                        if mode == JointTargetMode.POSITION:
                            tau_tot += kp_eff * (joint_target_q[target_q_start + k] - joint_q[coord_start + k])
                        elif mode == JointTargetMode.VELOCITY:
                            tau_tot += kd_eff * joint_target_qd[d]
                        elif mode == JointTargetMode.POSITION_VELOCITY:
                            tau_tot += (
                                kp_eff * (joint_target_q[target_q_start + k] - joint_q[coord_start + k])
                                + kd_eff * joint_target_qd[d]
                            )
                        bound = dt * tau_max
                        bnd_dof[w, slot] = d
                        bnd_art[w, slot] = art
                        bnd_lower[w, slot] = -bound
                        bnd_upper[w, slot] = bound
                        bnd_compliance[w, slot] = 1.0 / m_a
                        bnd_bias[w, slot] = -(dt * tau_tot) / m_a
                        bnd_key[w, slot] = 2 * d + 1


@wp.kernel
def detect_joint_limits(
    joint_type: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_art: wp.array[wp.int32],
    art_world: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_limit_lower: wp.array[wp.float32],
    joint_limit_upper: wp.array[wp.float32],
    joint_limit_ke: wp.array[wp.float32],
    joint_limit_kd: wp.array[wp.float32],
    stab: SimpleStabilizationStruct,
    inv_dt: wp.float32,
    max_lim_per_world: wp.int32,
    # outputs
    world_n_lim: wp.array[wp.int32],
    lim_dof: wp.array2d[wp.int32],
    lim_art: wp.array2d[wp.int32],
    lim_side: wp.array2d[wp.float32],
    lim_bias: wp.array2d[wp.float32],
    lim_compliance: wp.array2d[wp.float32],
    lim_key: wp.array2d[wp.int32],
):
    """Detect violated finite joint limits and compute their stabilization bias and compliance."""
    j = wp.tid()
    art = joint_art[j]
    if art < 0:
        return
    child = joint_child[j]
    if (body_flags[child] & BodyFlags.KINEMATIC) != 0:
        return

    jtype = joint_type[j]
    if jtype != JointType.PRISMATIC and jtype != JointType.REVOLUTE and jtype != JointType.D6:
        return

    w = art_world[art]
    dof_start = joint_qd_start[j]
    coord_start = joint_q_start[j]
    axis_count = joint_dof_dim[j, 0] + joint_dof_dim[j, 1]

    for k in range(axis_count):
        d = dof_start + k
        q = joint_q[coord_start + k]
        q_min = joint_limit_lower[d]
        q_max = joint_limit_upper[d]

        side = wp.float32(0.0)
        r_q = wp.float32(0.0)
        if q_min > -_JOINT_LIMIT_INF and q <= q_min:
            side = wp.float32(1.0)
            r_q = q - q_min
        elif q_max < _JOINT_LIMIT_INF and q >= q_max:
            side = wp.float32(-1.0)
            r_q = q_max - q

        if side != 0.0:
            slot = wp.atomic_add(world_n_lim, w, 1)
            if slot < max_lim_per_world:
                ke = wp.float32(0.0)
                kd = wp.float32(0.0)
                if stab.limit_compliance != 0:
                    ke = joint_limit_ke[d]
                    kd = joint_limit_kd[d]
                coeff, comp = _constraint_recovery_params(ke, kd, stab.limit_recovery_time, inv_dt, stab.beta)
                bias = wp.max(-stab.limit_recovery_speed, coeff * wp.min(0.0, r_q))
                lim_dof[w, slot] = d
                lim_art[w, slot] = art
                lim_side[w, slot] = side
                lim_bias[w, slot] = bias
                lim_compliance[w, slot] = comp
                lim_key[w, slot] = 2 * d + (0 if side > 0.0 else 1)


def _make_mix_func(mode: Literal["average", "multiply", "max", "min", "geometric_average"]):
    if mode == "average":

        @wp.func
        def _mix(a: wp.float32, b: wp.float32) -> wp.float32:
            return 0.5 * (a + b)

        return _mix
    if mode == "multiply":

        @wp.func
        def _mix(a: wp.float32, b: wp.float32) -> wp.float32:
            return a * b

        return _mix
    if mode == "max":

        @wp.func
        def _mix(a: wp.float32, b: wp.float32) -> wp.float32:
            return wp.max(a, b)

        return _mix
    if mode == "min":

        @wp.func
        def _mix(a: wp.float32, b: wp.float32) -> wp.float32:
            return wp.min(a, b)

        return _mix
    if mode == "geometric_average":

        @wp.func
        def _mix(a: wp.float32, b: wp.float32) -> wp.float32:
            return wp.sqrt(wp.max(0.0, a * b))

        return _mix
    raise ValueError(f"Unsupported material mix mode: {mode!r}")


@functools.cache
def make_extract_contacts_kernel(
    friction_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"],
    restitution_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"],
    cull_unreachable: bool,
):
    """Create a specialized kernel converting Newton ``Contacts`` into per-world Simple contacts."""
    mix_friction = _make_mix_func(friction_mix_mode)
    mix_restitution = _make_mix_func(restitution_mix_mode)

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _extract_contacts(
        num_worlds: wp.int32,
        max_con_per_world: wp.int32,
        dt: wp.float32,
        inv_dt: wp.float32,
        stab: SimpleStabilizationStruct,
        # model arrays
        shape_body: wp.array[wp.int32],
        shape_world: wp.array[wp.int32],
        shape_margin: wp.array[wp.float32],
        shape_mu: wp.array[wp.float32],
        shape_restitution: wp.array[wp.float32],
        shape_ke: wp.array[wp.float32],
        shape_kd: wp.array[wp.float32],
        shape_friction_mode: wp.array[wp.int32],
        body_flags: wp.array[wp.int32],
        body_com: wp.array[wp.vec3f],
        body_art: wp.array[wp.int32],
        # state arrays
        body_q: wp.array[wp.transformf],
        body_qd: wp.array[wp.spatial_vectorf],
        # newton contacts
        contact_count: wp.array[wp.int32],
        contact_shape0: wp.array[wp.int32],
        contact_shape1: wp.array[wp.int32],
        contact_point0: wp.array[wp.vec3f],
        contact_point1: wp.array[wp.vec3f],
        contact_offset0: wp.array[wp.vec3f],
        contact_offset1: wp.array[wp.vec3f],
        contact_normal: wp.array[wp.vec3f],
        contact_margin0: wp.array[wp.float32],
        contact_margin1: wp.array[wp.float32],
        contact_stiffness: wp.array[wp.float32],
        contact_damping: wp.array[wp.float32],
        contact_surface_vel: wp.array[wp.vec3f],
        # outputs
        world_n_con: wp.array[wp.int32],
        con_body_a: wp.array2d[wp.int32],
        con_body_b: wp.array2d[wp.int32],
        con_art_a: wp.array2d[wp.int32],
        con_art_b: wp.array2d[wp.int32],
        con_pos_a: wp.array2d[wp.vec3f],
        con_pos_b: wp.array2d[wp.vec3f],
        con_t1: wp.array2d[wp.vec3f],
        con_t2: wp.array2d[wp.vec3f],
        con_n: wp.array2d[wp.vec3f],
        con_mu: wp.array2d[wp.float32],
        con_eps: wp.array2d[wp.float32],
        con_bias_n: wp.array2d[wp.float32],
        con_compliance_n: wp.array2d[wp.float32],
        con_surf_vel: wp.array2d[wp.vec3f],
        con_pair_key: wp.array2d[wp.int64],
        con_newton_idx: wp.array2d[wp.int32],
        con_swapped: wp.array2d[wp.int32],
    ):
        cid = wp.tid()
        if cid >= contact_count[0]:
            return

        sid0 = contact_shape0[cid]
        sid1 = contact_shape1[cid]
        if sid0 < 0 or sid1 < 0:
            return

        bid0 = shape_body[sid0]
        bid1 = shape_body[sid1]
        wid0 = shape_world[sid0]
        wid1 = shape_world[sid1]
        wid = wid0 if wid0 >= 0 else wid1
        if wid < 0 and num_worlds == 1:
            wid = 0
        if wid < 0 or wid >= num_worlds:
            return

        X0 = wp.transform_identity()
        if bid0 >= 0:
            X0 = body_q[bid0]
        X1 = wp.transform_identity()
        if bid1 >= 0:
            X1 = body_q[bid1]

        p0_world = wp.transform_point(X0, contact_point0[cid])
        p1_world = wp.transform_point(X1, contact_point1[cid])
        m0 = contact_margin0[cid]
        m1 = contact_margin1[cid]
        normal = contact_normal[cid]

        distance = contact_surface_separation(p0_world, p1_world, normal, m0, m1)

        # Cull speculative contacts that cannot close their gap within the step
        if wp.static(cull_unreachable):
            if distance > stab.delta:
                v0 = wp.vec3f(0.0)
                if bid0 >= 0:
                    qd0 = body_qd[bid0]
                    r0 = p0_world - wp.transform_point(X0, body_com[bid0])
                    v0 = wp.spatial_top(qd0) + wp.cross(wp.spatial_bottom(qd0), r0)
                v1 = wp.vec3f(0.0)
                if bid1 >= 0:
                    qd1 = body_qd[bid1]
                    r1 = p1_world - wp.transform_point(X1, body_com[bid1])
                    v1 = wp.spatial_top(qd1) + wp.cross(wp.spatial_bottom(qd1), r1)
                approach_speed = wp.max(0.0, -wp.dot(v1 - v0, normal))
                if distance - stab.delta > dt * (_UNREACHABLE_SPEED_SCALE * approach_speed + _UNREACHABLE_SPEED_MARGIN):
                    return

        os0 = _safe_div(m0 - shape_margin[sid0], m0)
        os1 = _safe_div(m1 - shape_margin[sid1], m1)
        p0_surf = contact_surface_point(X0, contact_point0[cid], contact_offset0[cid] * os0)
        p1_surf = contact_surface_point(X1, contact_point1[cid], contact_offset1[cid] * os1)

        surf_vel = wp.vec3f(0.0)
        if contact_surface_vel:
            surf_vel = contact_surface_vel[cid]

        # Canonicalize so static body is always A (bid_a < 0) and dynamic body is B (bid_b >= 0)
        swapped = wp.int32(0)
        if bid1 < 0:
            swapped = wp.int32(1)
            gid_a = sid1
            gid_b = sid0
            bid_a = bid1
            bid_b = bid0
            pos_a = p1_surf
            pos_b = p0_surf
            normal = -normal
            surf_vel = -surf_vel
        else:
            gid_a = sid0
            gid_b = sid1
            bid_a = bid0
            bid_b = bid1
            pos_a = p0_surf
            pos_b = p1_surf

        art_a = body_art[bid_a] if bid_a >= 0 else wp.int32(-1)
        art_b = body_art[bid_b] if bid_b >= 0 else wp.int32(-1)
        kin_a = bid_a < 0 or art_a < 0 or (body_flags[bid_a] & BodyFlags.KINEMATIC) != 0
        kin_b = bid_b < 0 or art_b < 0 or (body_flags[bid_b] & BodyFlags.KINEMATIC) != 0
        if kin_a and kin_b:
            return
        if kin_b and not kin_a:
            # Swap so dynamic body is always B
            swapped = 1 - swapped
            tmp_g = gid_a
            gid_a = gid_b
            gid_b = tmp_g
            tmp_b = bid_a
            bid_a = bid_b
            bid_b = tmp_b
            tmp_a = art_a
            art_a = art_b
            art_b = tmp_a
            tmp_p = pos_a
            pos_a = pos_b
            pos_b = tmp_p
            normal = -normal
            surf_vel = -surf_vel
        if kin_a:
            art_a = wp.int32(-1)

        # Material properties
        mu = mix_friction(shape_mu[sid0], shape_mu[sid1])
        if contact_friction_mode(shape_friction_mode, sid0, sid1) == int(ShapeFrictionMode.NONE):
            mu = wp.float32(0.0)
        eps = mix_restitution(shape_restitution[sid0], shape_restitution[sid1])

        # Compliance & stabilization
        stiffness = wp.float32(0.0)
        damping = wp.float32(0.0)
        if stab.contact_compliance != 0:
            stiffness = 0.5 * (shape_ke[sid0] + shape_ke[sid1])
            damping = 0.5 * (shape_kd[sid0] + shape_kd[sid1])
            if contact_stiffness and contact_stiffness[cid] > 0.0:
                stiffness = contact_stiffness[cid]
                damping = contact_damping[cid]
        coeff, compliance = _constraint_recovery_params(
            stiffness, damping, stab.contact_recovery_time, inv_dt, stab.gamma
        )
        if compliance > 0.0:
            eps = wp.float32(0.0)

        pen = wp.sign(distance) * wp.max(0.0, wp.abs(distance) - stab.delta)
        xi = inv_dt * pen
        xi_relaxed = wp.max(-stab.contact_recovery_speed, coeff * wp.min(0.0, pen)) + wp.max(0.0, xi)

        # Gate restitution on separated contacts that do not close within the step
        if eps > 0.0 and pen > 0.0:
            qd_b = body_qd[bid_b]
            r_b = pos_b - wp.transform_point(body_q[bid_b], body_com[bid_b])
            v_rel = wp.spatial_top(qd_b) + wp.cross(wp.spatial_bottom(qd_b), r_b)
            if bid_a >= 0:
                qd_a = body_qd[bid_a]
                r_a = pos_a - wp.transform_point(body_q[bid_a], body_com[bid_a])
                v_rel -= wp.spatial_top(qd_a) + wp.cross(wp.spatial_bottom(qd_a), r_a)
            if wp.dot(normal, v_rel) + xi >= 0.0:
                eps = wp.float32(0.0)
            else:
                xi_relaxed = wp.float32(0.0)

        alpha_stab = wp.where(eps >= 1.0, wp.float32(0.0), wp.float32(1.0))

        slot = wp.atomic_add(world_n_con, wid, 1)
        if slot >= max_con_per_world:
            return

        t1, t2 = _make_contact_tangents(normal)
        con_body_a[wid, slot] = bid_a
        con_body_b[wid, slot] = bid_b
        con_art_a[wid, slot] = art_a
        con_art_b[wid, slot] = art_b
        con_pos_a[wid, slot] = pos_a
        con_pos_b[wid, slot] = pos_b
        con_t1[wid, slot] = t1
        con_t2[wid, slot] = t2
        con_n[wid, slot] = normal
        con_mu[wid, slot] = mu
        con_eps[wid, slot] = eps
        con_bias_n[wid, slot] = alpha_stab * xi_relaxed
        con_compliance_n[wid, slot] = compliance
        con_surf_vel[wid, slot] = surf_vel
        con_pair_key[wid, slot] = _pack_shape_pair_key(gid_a, gid_b)
        con_newton_idx[wid, slot] = cid
        con_swapped[wid, slot] = swapped

    return _extract_contacts


@wp.func
def _forward_solve_inplace_strided(
    n_dofs: wp.int32,
    min_dof: wp.int32,
    H_off: wp.int32,
    H_L: wp.array[wp.float32],
    w_row: wp.array[wp.float32],
    w_base: wp.int32,
    row_stride: wp.int32,
):
    """Solve ``L * w = j`` in place for strided ``w_row[w_base + k * row_stride]``, skipping leading zeros."""
    for i in range(min_dof, n_dofs):
        s = w_row[w_base + i * row_stride]
        row_off = H_off + i * n_dofs
        for k in range(min_dof, i):
            s -= H_L[row_off + k] * w_row[w_base + k * row_stride]
        w_row[w_base + i * row_stride] = s / H_L[row_off + i]


@wp.kernel
def build_constraint_W_and_rhs(
    max_rows_per_world: wp.int32,
    max_art_dofs: wp.int32,
    has_multi_art: wp.int32,
    max_bnd_per_world: wp.int32,
    max_lim_per_world: wp.int32,
    max_con_per_world: wp.int32,
    world_n_bnd: wp.array[wp.int32],
    world_n_lim: wp.array[wp.int32],
    world_n_con: wp.array[wp.int32],
    # articulation metadata
    art_H_start: wp.array[wp.int32],
    art_dof_start: wp.array[wp.int32],
    art_dof_count: wp.array[wp.int32],
    joint_ancestor: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    body_joint: wp.array[wp.int32],
    # dynamics data
    joint_S_s: wp.array[wp.spatial_vector],
    body_solve_origin: wp.array[wp.vec3f],
    H_L: wp.array[wp.float32],
    joint_qd_in: wp.array[wp.float32],
    joint_v_free: wp.array[wp.float32],
    # bounded constraints
    bnd_dof: wp.array2d[wp.int32],
    bnd_art: wp.array2d[wp.int32],
    bnd_lower: wp.array2d[wp.float32],
    bnd_upper: wp.array2d[wp.float32],
    bnd_compliance: wp.array2d[wp.float32],
    bnd_bias: wp.array2d[wp.float32],
    # limit constraints
    lim_dof: wp.array2d[wp.int32],
    lim_art: wp.array2d[wp.int32],
    lim_side: wp.array2d[wp.float32],
    lim_bias: wp.array2d[wp.float32],
    lim_compliance: wp.array2d[wp.float32],
    # contact constraints
    con_body_a: wp.array2d[wp.int32],
    con_body_b: wp.array2d[wp.int32],
    con_art_a: wp.array2d[wp.int32],
    con_art_b: wp.array2d[wp.int32],
    con_pos_a: wp.array2d[wp.vec3f],
    con_pos_b: wp.array2d[wp.vec3f],
    con_t1: wp.array2d[wp.vec3f],
    con_t2: wp.array2d[wp.vec3f],
    con_n: wp.array2d[wp.vec3f],
    con_eps: wp.array2d[wp.float32],
    con_bias_n: wp.array2d[wp.float32],
    con_compliance_n: wp.array2d[wp.float32],
    con_surf_vel: wp.array2d[wp.vec3f],
    # outputs
    world_dim: wp.array[wp.int32],
    row_art0: wp.array2d[wp.int32],
    row_art1: wp.array2d[wp.int32],
    row_min_dof0: wp.array2d[wp.int32],
    row_min_dof1: wp.array2d[wp.int32],
    row_W0: wp.array[wp.float32],
    row_W1: wp.array[wp.float32],
    row_vf: wp.array2d[wp.float32],
    row_compliance: wp.array2d[wp.float32],
    row_bound_lower: wp.array2d[wp.float32],
    row_bound_upper: wp.array2d[wp.float32],
):
    """Build ``W_r = L_a^{-1} J_r^T`` and free constraint velocity ``v_f[w, r]`` for every active row.

    One thread per ``(world, row)``. Stores ``W1`` (and ``W0`` if a contact links two
    distinct articulations) in coalesced transposed layout ``((w * max_art_dofs + k) * max_rows + r)``
    so adjacent row threads access contiguous memory.
    """
    w, r = wp.tid()
    n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
    n_lim = wp.min(world_n_lim[w], max_lim_per_world)
    n_con = wp.min(world_n_con[w], max_con_per_world)
    m = n_bnd + n_lim + 3 * n_con
    if r == 0:
        world_dim[w] = m
    if r >= m:
        return

    w_base = w * max_art_dofs * max_rows_per_world + r

    if r < n_bnd:
        # Bounded joint constraint row
        art = bnd_art[w, r]
        d = bnd_dof[w, r]
        dof0 = art_dof_start[art]
        n_dofs = art_dof_count[art]
        d_loc = d - dof0

        row_art0[w, r] = -1
        row_art1[w, r] = art
        row_min_dof0[w, r] = 0
        row_min_dof1[w, r] = d_loc
        row_vf[w, r] = joint_v_free[d] + bnd_bias[w, r]
        row_compliance[w, r] = bnd_compliance[w, r]
        row_bound_lower[w, r] = bnd_lower[w, r]
        row_bound_upper[w, r] = bnd_upper[w, r]

        row_W1[w_base + d_loc * max_rows_per_world] = 1.0
        for k in range(d_loc + 1, n_dofs):
            row_W1[w_base + k * max_rows_per_world] = 0.0
        _forward_solve_inplace_strided(n_dofs, d_loc, art_H_start[art], H_L, row_W1, w_base, max_rows_per_world)
        return

    if r < n_bnd + n_lim:
        # Unilateral joint-limit constraint row
        l_idx = r - n_bnd
        art = lim_art[w, l_idx]
        d = lim_dof[w, l_idx]
        s = lim_side[w, l_idx]
        dof0 = art_dof_start[art]
        n_dofs = art_dof_count[art]
        d_loc = d - dof0

        row_art0[w, r] = -1
        row_art1[w, r] = art
        row_min_dof0[w, r] = 0
        row_min_dof1[w, r] = d_loc
        row_vf[w, r] = s * joint_v_free[d] + lim_bias[w, l_idx]
        row_compliance[w, r] = lim_compliance[w, l_idx]

        row_W1[w_base + d_loc * max_rows_per_world] = s
        for k in range(d_loc + 1, n_dofs):
            row_W1[w_base + k * max_rows_per_world] = 0.0
        _forward_solve_inplace_strided(n_dofs, d_loc, art_H_start[art], H_L, row_W1, w_base, max_rows_per_world)
        return

    # Unilateral 3D frictional contact row
    c_off = r - n_bnd - n_lim
    cid = c_off // 3
    comp = c_off - 3 * cid

    if comp == 0:
        axis = con_t1[w, cid]
    elif comp == 1:
        axis = con_t2[w, cid]
    else:
        axis = con_n[w, cid]

    bid_a = con_body_a[w, cid]
    bid_b = con_body_b[w, cid]
    art_a = con_art_a[w, cid]
    art_b = con_art_b[w, cid]

    dof0_b = art_dof_start[art_b]
    n_dofs_b = art_dof_count[art_b]
    for k in range(n_dofs_b):
        row_W1[w_base + k * max_rows_per_world] = 0.0

    # Walk ancestor chain of body B to assemble +J_B
    r_b = con_pos_b[w, cid] - body_solve_origin[bid_b]
    wrench_b = wp.spatial_vector(axis, wp.cross(r_b, axis))
    min_dof_b = n_dofs_b
    j_cur = body_joint[bid_b]
    while j_cur != -1:
        d0 = joint_qd_start[j_cur]
        d1 = joint_qd_start[j_cur + 1]
        for d in range(d0, d1):
            d_loc = d - dof0_b
            row_W1[w_base + d_loc * max_rows_per_world] += wp.dot(wrench_b, joint_S_s[d])
            if d_loc < min_dof_b:
                min_dof_b = d_loc
        j_cur = joint_ancestor[j_cur]

    # Handle body A if dynamic
    same_art = art_a == art_b
    use_art0 = wp.int32(0)
    n_dofs_a = wp.int32(0)
    dof0_a = wp.int32(0)
    min_dof_a = wp.int32(0)
    if art_a >= 0 and bid_a >= 0:
        r_a = con_pos_a[w, cid] - body_solve_origin[bid_a]
        wrench_a = wp.spatial_vector(axis, wp.cross(r_a, axis))
        if same_art:
            j_cur = body_joint[bid_a]
            while j_cur != -1:
                d0 = joint_qd_start[j_cur]
                d1 = joint_qd_start[j_cur + 1]
                for d in range(d0, d1):
                    d_loc = d - dof0_b
                    row_W1[w_base + d_loc * max_rows_per_world] -= wp.dot(wrench_a, joint_S_s[d])
                    if d_loc < min_dof_b:
                        min_dof_b = d_loc
                j_cur = joint_ancestor[j_cur]
        elif has_multi_art != 0:
            use_art0 = wp.int32(1)
            dof0_a = art_dof_start[art_a]
            n_dofs_a = art_dof_count[art_a]
            min_dof_a = n_dofs_a
            for k in range(n_dofs_a):
                row_W0[w_base + k * max_rows_per_world] = 0.0
            j_cur = body_joint[bid_a]
            while j_cur != -1:
                d0 = joint_qd_start[j_cur]
                d1 = joint_qd_start[j_cur + 1]
                for d in range(d0, d1):
                    d_loc = d - dof0_a
                    row_W0[w_base + d_loc * max_rows_per_world] -= wp.dot(wrench_a, joint_S_s[d])
                    if d_loc < min_dof_a:
                        min_dof_a = d_loc
                j_cur = joint_ancestor[j_cur]

    # Compute J_r @ v_free (and J_r @ v_minus for restitution) before overwriting W in place
    eps = con_eps[w, cid] if comp == 2 else wp.float32(0.0)
    vf = wp.dot(axis, con_surf_vel[w, cid])
    vm = wp.float32(0.0)
    for k in range(min_dof_b, n_dofs_b):
        jk = row_W1[w_base + k * max_rows_per_world]
        if jk != 0.0:
            vf += jk * joint_v_free[dof0_b + k]
            if eps > 0.0:
                vm += jk * joint_qd_in[dof0_b + k]
    if use_art0 != 0:
        for k in range(min_dof_a, n_dofs_a):
            jk = row_W0[w_base + k * max_rows_per_world]
            if jk != 0.0:
                vf += jk * joint_v_free[dof0_a + k]
                if eps > 0.0:
                    vm += jk * joint_qd_in[dof0_a + k]

    if comp == 2:
        vf += con_bias_n[w, cid] + eps * vm
        row_compliance[w, r] = con_compliance_n[w, cid]
    else:
        row_compliance[w, r] = 0.0

    row_vf[w, r] = vf
    row_art1[w, r] = art_b
    row_art0[w, r] = art_a if use_art0 != 0 else wp.int32(-1)
    row_min_dof1[w, r] = min_dof_b
    row_min_dof0[w, r] = min_dof_a if use_art0 != 0 else wp.int32(0)

    # In-place forward triangular solve: W = L^{-1} J^T
    if min_dof_b < n_dofs_b:
        _forward_solve_inplace_strided(n_dofs_b, min_dof_b, art_H_start[art_b], H_L, row_W1, w_base, max_rows_per_world)
    if use_art0 != 0 and min_dof_a < n_dofs_a:
        _forward_solve_inplace_strided(n_dofs_a, min_dof_a, art_H_start[art_a], H_L, row_W0, w_base, max_rows_per_world)


@wp.kernel
def warmstart_constraints(
    max_bnd_per_world: wp.int32,
    max_lim_per_world: wp.int32,
    max_con_per_world: wp.int32,
    pos_tol_sq: wp.float32,
    warmstart_scale: wp.float32,
    world_n_bnd: wp.array[wp.int32],
    world_n_lim: wp.array[wp.int32],
    world_n_con: wp.array[wp.int32],
    # current constraint identifiers
    bnd_key: wp.array2d[wp.int32],
    lim_key: wp.array2d[wp.int32],
    con_pair_key: wp.array2d[wp.int64],
    con_pos_b: wp.array2d[wp.vec3f],
    con_t1: wp.array2d[wp.vec3f],
    con_t2: wp.array2d[wp.vec3f],
    con_n: wp.array2d[wp.vec3f],
    # previous-step caches
    prev_n_bnd: wp.array[wp.int32],
    prev_bnd_key: wp.array2d[wp.int32],
    prev_bnd_lam: wp.array2d[wp.float32],
    prev_bnd_vel: wp.array2d[wp.float32],
    prev_n_lim: wp.array[wp.int32],
    prev_lim_key: wp.array2d[wp.int32],
    prev_lim_lam: wp.array2d[wp.float32],
    prev_lim_vel: wp.array2d[wp.float32],
    prev_n_con: wp.array[wp.int32],
    prev_con_key: wp.array2d[wp.int64],
    prev_con_pos: wp.array2d[wp.vec3f],
    prev_con_f_world: wp.array2d[wp.vec3f],
    prev_con_v_world: wp.array2d[wp.vec3f],
    # outputs: physical initial guesses for PADMM
    init_lam: wp.array2d[wp.float32],
    init_vel: wp.array2d[wp.float32],
):
    """Match active constraints against previous-step caches to initialize PADMM warm-starts."""
    w, eid = wp.tid()
    n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
    n_lim = wp.min(world_n_lim[w], max_lim_per_world)
    n_con = wp.min(world_n_con[w], max_con_per_world)
    if eid >= n_bnd + n_lim + n_con:
        return

    if eid < n_bnd:
        key = bnd_key[w, eid]
        p_n = prev_n_bnd[w]
        lam = wp.float32(0.0)
        vel = wp.float32(0.0)
        for j in range(p_n):
            if prev_bnd_key[w, j] == key:
                lam = warmstart_scale * prev_bnd_lam[w, j]
                vel = prev_bnd_vel[w, j]
                break
        init_lam[w, eid] = lam
        init_vel[w, eid] = vel
        return

    if eid < n_bnd + n_lim:
        l_idx = eid - n_bnd
        row = n_bnd + l_idx
        key = lim_key[w, l_idx]
        p_n = prev_n_lim[w]
        lam = wp.float32(0.0)
        vel = wp.float32(0.0)
        for j in range(p_n):
            if prev_lim_key[w, j] == key:
                lam = warmstart_scale * prev_lim_lam[w, j]
                vel = prev_lim_vel[w, j]
                break
        init_lam[w, row] = lam
        init_vel[w, row] = vel
        return

    c_idx = eid - n_bnd - n_lim
    row0 = n_bnd + n_lim + 3 * c_idx
    pkey = con_pair_key[w, c_idx]
    pos = con_pos_b[w, c_idx]
    p_n = prev_n_con[w]

    best_j = wp.int32(-1)
    best_dist_sq = pos_tol_sq
    for j in range(p_n):
        if prev_con_key[w, j] == pkey:
            d_sq = wp.length_sq(pos - prev_con_pos[w, j])
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                best_j = j

    if best_j >= 0:
        f_w = prev_con_f_world[w, best_j] * warmstart_scale
        v_w = prev_con_v_world[w, best_j]
        t1 = con_t1[w, c_idx]
        t2 = con_t2[w, c_idx]
        n = con_n[w, c_idx]
        init_lam[w, row0 + 0] = wp.dot(t1, f_w)
        init_lam[w, row0 + 1] = wp.dot(t2, f_w)
        init_lam[w, row0 + 2] = wp.max(wp.float32(0.0), wp.dot(n, f_w))
        init_vel[w, row0 + 0] = wp.dot(t1, v_w)
        init_vel[w, row0 + 1] = wp.dot(t2, v_w)
        init_vel[w, row0 + 2] = wp.dot(n, v_w)
    else:
        init_lam[w, row0 + 0] = 0.0
        init_lam[w, row0 + 1] = 0.0
        init_lam[w, row0 + 2] = 0.0
        init_vel[w, row0 + 0] = 0.0
        init_vel[w, row0 + 1] = 0.0
        init_vel[w, row0 + 2] = 0.0


@wp.kernel
def update_warmstart_cache(
    max_bnd_per_world: wp.int32,
    max_lim_per_world: wp.int32,
    max_con_per_world: wp.int32,
    world_n_bnd: wp.array[wp.int32],
    world_n_lim: wp.array[wp.int32],
    world_n_con: wp.array[wp.int32],
    bnd_key: wp.array2d[wp.int32],
    lim_key: wp.array2d[wp.int32],
    con_pair_key: wp.array2d[wp.int64],
    con_pos_b: wp.array2d[wp.vec3f],
    con_t1: wp.array2d[wp.vec3f],
    con_t2: wp.array2d[wp.vec3f],
    con_n: wp.array2d[wp.vec3f],
    sol_lam: wp.array2d[wp.float32],
    sol_vel: wp.array2d[wp.float32],
    # outputs
    prev_n_bnd: wp.array[wp.int32],
    prev_bnd_key: wp.array2d[wp.int32],
    prev_bnd_lam: wp.array2d[wp.float32],
    prev_bnd_vel: wp.array2d[wp.float32],
    prev_n_lim: wp.array[wp.int32],
    prev_lim_key: wp.array2d[wp.int32],
    prev_lim_lam: wp.array2d[wp.float32],
    prev_lim_vel: wp.array2d[wp.float32],
    prev_n_con: wp.array[wp.int32],
    prev_con_key: wp.array2d[wp.int64],
    prev_con_pos: wp.array2d[wp.vec3f],
    prev_con_f_world: wp.array2d[wp.vec3f],
    prev_con_v_world: wp.array2d[wp.vec3f],
):
    """Save terminal constraint impulses and velocities into world-frame caches for the next step."""
    w, eid = wp.tid()
    n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
    n_lim = wp.min(world_n_lim[w], max_lim_per_world)
    n_con = wp.min(world_n_con[w], max_con_per_world)
    if eid == 0:
        prev_n_bnd[w] = n_bnd
        prev_n_lim[w] = n_lim
        prev_n_con[w] = n_con

    if eid >= n_bnd + n_lim + n_con:
        return

    if eid < n_bnd:
        prev_bnd_key[w, eid] = bnd_key[w, eid]
        prev_bnd_lam[w, eid] = sol_lam[w, eid]
        prev_bnd_vel[w, eid] = sol_vel[w, eid]
        return

    if eid < n_bnd + n_lim:
        l_idx = eid - n_bnd
        row = n_bnd + l_idx
        prev_lim_key[w, l_idx] = lim_key[w, l_idx]
        prev_lim_lam[w, l_idx] = sol_lam[w, row]
        prev_lim_vel[w, l_idx] = sol_vel[w, row]
        return

    c_idx = eid - n_bnd - n_lim
    row0 = n_bnd + n_lim + 3 * c_idx
    t1 = con_t1[w, c_idx]
    t2 = con_t2[w, c_idx]
    n = con_n[w, c_idx]
    f_w = t1 * sol_lam[w, row0 + 0] + t2 * sol_lam[w, row0 + 1] + n * sol_lam[w, row0 + 2]
    v_w = t1 * sol_vel[w, row0 + 0] + t2 * sol_vel[w, row0 + 1] + n * sol_vel[w, row0 + 2]

    prev_con_key[w, c_idx] = con_pair_key[w, c_idx]
    prev_con_pos[w, c_idx] = con_pos_b[w, c_idx]
    prev_con_f_world[w, c_idx] = f_w
    prev_con_v_world[w, c_idx] = v_w


@wp.kernel
def accumulate_constraint_impulses(
    max_rows_per_world: wp.int32,
    max_art_dofs: wp.int32,
    has_multi_art: wp.int32,
    art_world: wp.array[wp.int32],
    art_dof_start: wp.array[wp.int32],
    art_dof_count: wp.array[wp.int32],
    world_dim: wp.array[wp.int32],
    row_art0: wp.array2d[wp.int32],
    row_art1: wp.array2d[wp.int32],
    row_min_dof0: wp.array2d[wp.int32],
    row_min_dof1: wp.array2d[wp.int32],
    row_W0: wp.array[wp.float32],
    row_W1: wp.array[wp.float32],
    sol_lam: wp.array2d[wp.float32],
    # output: u_a = L_a^{-1} (J_c^T lambda) per DOF
    u_constraint: wp.array[wp.float32],
):
    """Gather ``u_a[d_loc] = sum_r lambda_r * W_{r, a}[d_loc]`` without atomics.

    Launch with ``dim = (articulation_count, max_art_dofs)``.
    Reads ``W`` in transposed layout ``((w * max_art_dofs + d_loc) * max_rows + r)`` for unit-stride loads.
    """
    art, d_loc = wp.tid()
    n_dofs = art_dof_count[art]
    if d_loc >= n_dofs:
        return

    w = art_world[art]
    m = world_dim[w]
    dof_global = art_dof_start[art] + d_loc

    acc = wp.float32(0.0)
    w_k_base = (w * max_art_dofs + d_loc) * max_rows_per_world
    for r in range(m):
        lam = sol_lam[w, r]
        if lam != 0.0:
            if row_art1[w, r] == art and d_loc >= row_min_dof1[w, r]:
                acc += lam * row_W1[w_k_base + r]
            if has_multi_art != 0 and row_art0[w, r] == art and d_loc >= row_min_dof0[w, r]:
                acc += lam * row_W0[w_k_base + r]

    u_constraint[dof_global] = acc


@wp.kernel
def populate_contact_forces_observable(
    max_bnd_per_world: wp.int32,
    max_lim_per_world: wp.int32,
    max_con_per_world: wp.int32,
    inv_dt: wp.float32,
    world_n_bnd: wp.array[wp.int32],
    world_n_lim: wp.array[wp.int32],
    world_n_con: wp.array[wp.int32],
    con_t1: wp.array2d[wp.vec3f],
    con_t2: wp.array2d[wp.vec3f],
    con_n: wp.array2d[wp.vec3f],
    con_newton_idx: wp.array2d[wp.int32],
    con_swapped: wp.array2d[wp.int32],
    sol_lam: wp.array2d[wp.float32],
    newton_shape0: wp.array[wp.int32],
    newton_point0: wp.array[wp.vec3f],
    shape_body: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    body_q: wp.array[wp.transformf],
    # output
    contact_f: wp.array[wp.spatial_vectorf],
):
    """Export solved contact impulses as world-frame wrenches on Newton's body0 at COM."""
    w, cid = wp.tid()
    n_con = wp.min(world_n_con[w], max_con_per_world)
    if cid >= n_con:
        return

    n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
    n_lim = wp.min(world_n_lim[w], max_lim_per_world)
    row0 = n_bnd + n_lim + 3 * cid

    # Force on body B by body A in world frame
    t1 = con_t1[w, cid]
    t2 = con_t2[w, cid]
    n = con_n[w, cid]
    f_b_world = (t1 * sol_lam[w, row0 + 0] + t2 * sol_lam[w, row0 + 1] + n * sol_lam[w, row0 + 2]) * inv_dt

    # Newton convention: wrench on body0 by body1 at body0's COM
    f_0_world = f_b_world if con_swapped[w, cid] != 0 else -f_b_world
    ncid = con_newton_idx[w, cid]
    sid0 = newton_shape0[ncid]
    bid0 = shape_body[sid0]
    if bid0 >= 0:
        X0 = body_q[bid0]
        r_pt = wp.transform_point(X0, newton_point0[ncid])
        r_com = wp.transform_point(X0, body_com[bid0])
        tau_0 = wp.cross(r_pt - r_com, f_0_world)
    else:
        tau_0 = wp.vec3f(0.0)
    contact_f[ncid] = wp.spatial_vector(f_0_world, tau_0)
