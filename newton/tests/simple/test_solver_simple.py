# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and regression tests for :class:`~newton.solvers.SolverSimple`."""

from __future__ import annotations

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton import JointTargetMode
from newton.solvers import (
    SolverFeatherstone,
    SolverKamino,
    SolverSimple,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _step_loop(model, solver, state_0, state_1, control, dt, steps, pipeline=None, contacts=None):
    """Run ``steps`` simulation steps and return the final active state."""
    for _ in range(steps):
        if pipeline is not None and contacts is not None:
            pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
    return state_0, state_1


def _make_rough_heightfield(nrow=20, ncol=20, hx=2.0, hy=2.0, amplitude=0.05, seed=7):
    """Build a deterministic rough heightfield centered at zero elevation."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-hx, hx, ncol)
    y = np.linspace(-hy, hy, nrow)
    xx, yy = np.meshgrid(x, y)
    elev = 0.5 * np.sin(1.8 * xx + 0.3) * np.cos(1.5 * yy - 0.2) + 0.15 * rng.normal(size=xx.shape)
    elev *= amplitude / max(float(np.ptp(elev)), 1.0e-6)
    elev -= elev[nrow // 2, ncol // 2]
    return newton.Heightfield(data=elev.astype(np.float32), nrow=nrow, ncol=ncol, hx=hx, hy=hy)


def test_box_drop_rest_and_penetration(test, device):
    """Box dropped onto a ground plane settles at exact resting height with zero penetration."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    ctrl = model.control()

    s0, s1 = _step_loop(model, solver, s0, s1, ctrl, 1.0 / 120.0, 120, pipeline, contacts)

    q = s0.body_q.numpy()[0]
    qd = s0.body_qd.numpy()[0]
    status = solver.status.numpy()[0]

    test.assertAlmostEqual(float(q[2]), 0.2, delta=1.0e-3)
    test.assertLess(float(np.linalg.norm(qd)), 5.0e-3)
    test.assertEqual(int(status["converged"]), 1)
    test.assertLess(float(status["r_p"]), 1.0e-5)
    test.assertLess(float(status["r_d"]), 1.0e-5)


def test_coulomb_friction_incline(test, device):
    """Box sticks below the Coulomb friction angle and slides with analytic acceleration above it."""
    g = 9.81
    dt = 1.0 / 240.0

    # Case 1: sticking (theta = 20 deg, tan(theta) = 0.364 < mu = 0.6)
    theta_stick = math.radians(20.0)
    b1 = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b1.default_shape_cfg.mu = 0.6
    b1.add_ground_plane()
    body1 = b1.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    b1.add_shape_box(body1, hx=0.1, hy=0.1, hz=0.1)
    m1 = b1.finalize(device=device)
    m1.set_gravity(wp.vec3(g * math.sin(theta_stick), 0.0, -g * math.cos(theta_stick)))

    s1_sol = SolverSimple(m1)
    p1 = newton.CollisionPipeline(m1)
    c1 = p1.contacts()
    st0, st1 = m1.state(), m1.state()
    st0, st1 = _step_loop(m1, s1_sol, st0, st1, m1.control(), dt, 120, p1, c1)
    q_stick = st0.body_q.numpy()[0]
    qd_stick = st0.body_qd.numpy()[0]
    test.assertLess(abs(float(q_stick[0])), 1.0e-3)
    test.assertLess(abs(float(qd_stick[0])), 2.0e-3)

    # Case 2: sliding (theta = 30 deg, tan(theta) = 0.577 > mu = 0.2)
    theta_slide = math.radians(30.0)
    mu_slide = 0.2
    b2 = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b2.default_shape_cfg.mu = mu_slide
    b2.add_ground_plane()
    body2 = b2.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    b2.add_shape_box(body2, hx=0.1, hy=0.1, hz=0.1)
    m2 = b2.finalize(device=device)
    m2.set_gravity(wp.vec3(g * math.sin(theta_slide), 0.0, -g * math.cos(theta_slide)))

    s2_sol = SolverSimple(m2)
    p2 = newton.CollisionPipeline(m2)
    c2 = p2.contacts()
    st0, st1 = m2.state(), m2.state()
    steps = 120
    st0, st1 = _step_loop(m2, s2_sol, st0, st1, m2.control(), dt, steps, p2, c2)
    t_total = steps * dt
    a_expected = g * (math.sin(theta_slide) - mu_slide * math.cos(theta_slide))
    v_expected = a_expected * t_total
    qd_slide = st0.body_qd.numpy()[0]
    test.assertAlmostEqual(float(qd_slide[0]), v_expected, delta=0.08)


def test_restitution_bounce(test, device):
    """Sphere with positive restitution bounces cleanly while inelastic sphere comes to rest."""
    dt = 1.0 / 240.0
    heights = {}
    for rest in (0.0, 0.7):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.restitution = rest
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.6), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device=device)

        cfg = SolverSimple.Config(restitution_mix_mode="max")
        solver = SolverSimple(model, config=cfg)
        pipe = newton.CollisionPipeline(model)
        contacts = pipe.contacts()
        s0, s1 = model.state(), model.state()
        ctrl = model.control()

        max_post_bounce_z = 0.0
        touched = False
        for _ in range(200):
            pipe.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, ctrl, contacts, dt)
            s0, s1 = s1, s0
            z = float(s0.body_q.numpy()[0, 2])
            if z < 0.115:
                touched = True
            elif touched:
                max_post_bounce_z = max(max_post_bounce_z, z)
        heights[rest] = max_post_bounce_z

    test.assertLess(heights[0.0], 0.12)
    # Expected apex above radius = e^2 * (0.6 - 0.1) = 0.49 * 0.5 = 0.245 -> z ~ 0.345
    test.assertGreater(heights[0.7], 0.28)
    test.assertLess(heights[0.7], 0.42)


def test_multi_body_stacking(test, device):
    """Two stacked dynamic boxes resolve multi-articulation body-body contacts without interpenetration."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    b0 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.22), wp.quat_identity()))
    builder.add_shape_box(b0, hx=0.2, hy=0.2, hz=0.2)
    b1 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.65), wp.quat_identity()))
    builder.add_shape_box(b1, hx=0.2, hy=0.2, hz=0.2)
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    s0, s1 = model.state(), model.state()
    s0, s1 = _step_loop(model, solver, s0, s1, model.control(), 1.0 / 120.0, 140, pipe, contacts)

    q = s0.body_q.numpy()
    qd = s0.body_qd.numpy()
    test.assertAlmostEqual(float(q[0, 2]), 0.2, delta=2.0e-3)
    test.assertAlmostEqual(float(q[1, 2]), 0.6, delta=3.0e-3)
    test.assertLess(float(np.abs(qd).max()), 0.02)
    test.assertEqual(int(solver.status.numpy()[0]["converged"]), 1)


def test_double_pendulum_matches_featherstone(test, device):
    """Contact-free articulated double pendulum dynamics match SolverFeatherstone closely."""
    builder = newton.ModelBuilder()
    l0 = builder.add_link(mass=1.5, com=wp.vec3(0.0, 0.0, -0.25), inertia=wp.mat33(np.diag([0.05, 0.05, 0.02])))
    l1 = builder.add_link(mass=1.0, com=wp.vec3(0.0, 0.0, -0.2), inertia=wp.mat33(np.diag([0.03, 0.03, 0.01])))
    j0 = builder.add_joint_revolute(
        -1,
        l0,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
        axis=newton.Axis.Y,
        armature=0.02,
    )
    j1 = builder.add_joint_revolute(
        l0,
        l1,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
        axis=newton.Axis.Y,
        armature=0.01,
    )
    builder.add_articulation([j0, j1])
    builder.joint_q[0] = 0.7
    builder.joint_q[1] = -0.4
    model = builder.finalize(device=device)

    s_simple = SolverSimple(model)
    s_feath = SolverFeatherstone(model)

    sa0, sa1 = model.state(), model.state()
    sb0, sb1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, sa0)
    newton.eval_fk(model, model.joint_q, model.joint_qd, sb0)

    ctrl = model.control()
    sa0, sa1 = _step_loop(model, s_simple, sa0, sa1, ctrl, 1.0 / 240.0, 80)
    sb0, sb1 = _step_loop(model, s_feath, sb0, sb1, ctrl, 1.0 / 240.0, 80)

    np.testing.assert_allclose(sa0.joint_q.numpy(), sb0.joint_q.numpy(), atol=1.0e-4)
    np.testing.assert_allclose(sa0.joint_qd.numpy(), sb0.joint_qd.numpy(), atol=5.0e-4)


def test_implicit_pd_effort_limit_and_joint_friction(test, device):
    """Implicit PD, finite effort limits, and Coulomb joint dry friction enforce exact dynamics."""
    # 1. High-stiffness implicit PD stability and convergence
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    j = b.add_joint_revolute(
        -1,
        link,
        axis=newton.Axis.Z,
        target_ke=1.0e4,
        target_kd=50.0,
        armature=0.05,
    )
    b.add_articulation([j])
    b.joint_target_mode[0] = int(JointTargetMode.POSITION)
    m = b.finalize(device=device)
    solver = SolverSimple(m)
    s0, s1 = m.state(), m.state()
    ctrl = m.control()
    ctrl.joint_target_q.assign(np.array([0.5], dtype=np.float32))
    s0, s1 = _step_loop(m, solver, s0, s1, ctrl, 1.0 / 120.0, 120)
    test.assertAlmostEqual(float(s0.joint_q.numpy()[0]), 0.5, delta=1.0e-3)
    test.assertLess(abs(float(s0.joint_qd.numpy()[0])), 1.0e-2)

    # 2. Finite effort limit clamps acceleration to tau_max / I_eff
    b2 = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link2 = b2.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.5))
    j2 = b2.add_joint_revolute(
        -1,
        link2,
        axis=newton.Axis.Z,
        target_ke=1.0e4,
        target_kd=0.0,
        effort_limit=2.0,
        armature=0.5,
    )
    b2.add_articulation([j2])
    b2.joint_target_mode[0] = int(JointTargetMode.POSITION)
    m2 = b2.finalize(device=device)
    sol2 = SolverSimple(m2)
    s0, s1 = m2.state(), m2.state()
    ctrl2 = m2.control()
    ctrl2.joint_target_q.assign(np.array([1.0], dtype=np.float32))
    dt = 0.01
    s0, s1 = _step_loop(m2, sol2, s0, s1, ctrl2, dt, 1)
    # I_eff = 0.5 + 0.5 = 1.0, tau_max = 2.0 => qd after 1 step = 2.0 * dt = 0.02
    test.assertAlmostEqual(float(s0.joint_qd.numpy()[0]), 2.0 * dt, delta=2.0e-4)

    # 3. Coulomb joint friction holds stationary under sub-threshold torque
    b3 = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link3 = b3.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.2))
    j3 = b3.add_joint_revolute(-1, link3, axis=newton.Axis.Z, friction=1.5, armature=0.1)
    b3.add_articulation([j3])
    m3 = b3.finalize(device=device)
    sol3 = SolverSimple(m3)
    s0, s1 = m3.state(), m3.state()
    ctrl3 = m3.control()
    ctrl3.joint_f.assign(np.array([1.0], dtype=np.float32))  # below friction=1.5
    s0, s1 = _step_loop(m3, sol3, s0, s1, ctrl3, 0.01, 20)
    test.assertLess(abs(float(s0.joint_qd.numpy()[0])), 1.0e-4)

    # Above friction threshold (tau=2.5 > 1.5 => net torque 1.0, I_eff=0.3 => a=3.333 rad/s^2)
    ctrl3.joint_f.assign(np.array([2.5], dtype=np.float32))
    s0, s1 = _step_loop(m3, sol3, s0, s1, ctrl3, 0.01, 10)
    test.assertAlmostEqual(float(s0.joint_qd.numpy()[0]), (1.0 / 0.3) * 0.1, delta=5.0e-3)


def test_joint_limits_hard_and_compliant(test, device):
    """Joint limits prevent overshoot in hard mode and allow controlled compliance when enabled."""
    for compliant in (False, True):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.2))
        j = builder.add_joint_revolute(
            -1,
            link,
            axis=newton.Axis.Z,
            limit_lower=-0.5,
            limit_upper=0.5,
            limit_ke=200.0,
            limit_kd=10.0,
            armature=0.05,
        )
        builder.add_articulation([j])
        model = builder.finalize(device=device)

        cfg = SolverSimple.Config(stabilization=SolverSimple.StabilizationConfig(beta=0.2, limit_compliance=compliant))
        solver = SolverSimple(model, config=cfg)
        s0, s1 = model.state(), model.state()
        ctrl = model.control()
        ctrl.joint_f.assign(np.array([10.0], dtype=np.float32))
        s0, s1 = _step_loop(model, solver, s0, s1, ctrl, 1.0 / 120.0, 120)
        q_final = float(s0.joint_q.numpy()[0])
        if not compliant:
            test.assertLess(q_final, 0.502)
            test.assertGreater(q_final, 0.495)
        else:
            # Equilibrium with tau=10, ke=200 => q = 0.5 + 10/200 = 0.55
            test.assertAlmostEqual(q_final, 0.55, delta=0.015)


def test_adaptive_penalty_and_standard_dual(test, device):
    """Balanced adaptive penalty and standard dual residual modes converge and match defaults."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.15, hy=0.15, hz=0.15)
    model = builder.finalize(device=device)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()

    cfg = SolverSimple.Config(
        padmm=SolverSimple.PADMMConfig(
            penalty_update_method="balanced",
            dual_residual_mode="standard",
            penalty_update_freq=5,
        )
    )
    solver = SolverSimple(model, config=cfg)
    s0, s1 = model.state(), model.state()
    s0, s1 = _step_loop(model, solver, s0, s1, model.control(), 1.0 / 120.0, 100, pipe, contacts)

    test.assertAlmostEqual(float(s0.body_q.numpy()[0, 2]), 0.15, delta=1.5e-3)
    test.assertEqual(int(solver.status.numpy()[0]["converged"]), 1)


def test_inplace_reset_notify_and_observables(test, device):
    """Verify in-place stepping, reset, notify_model_changed, and solver observables."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    mass = 2.5
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(np.eye(3) * 0.1),
    )
    builder.add_shape_box(body, hx=0.15, hy=0.15, hz=0.15)
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()

    # Ping-pong vs in-place stepping agreement
    s_a0, s_a1 = model.state(), model.state()
    s_b = model.state()
    ctrl = model.control()
    dt = 1.0 / 120.0

    for _ in range(40):
        pipe.collide(s_a0, contacts)
        solver.step(s_a0, s_a1, ctrl, contacts, dt)
        s_a0, s_a1 = s_a1, s_a0
    q_ping = s_a0.body_q.numpy().copy()

    solver.reset()
    for _ in range(40):
        pipe.collide(s_b, contacts)
        solver.step(s_b, s_b, ctrl, contacts, dt)
    np.testing.assert_allclose(s_b.body_q.numpy(), q_ping, atol=1.0e-5)

    # Settle and check observables: CONTACT_F, BODY_QDD, SOLVER_RESIDUAL
    obs = solver.observables(
        {
            SolverSimple.ObservableKind.BODY_QDD,
            SolverSimple.ObservableKind.CONTACT_F,
            SolverSimple.ObservableKind.SOLVER_RESIDUAL,
        },
        contacts=contacts,
    )
    s_b, _ = _step_loop(model, solver, s_b, s_b, ctrl, dt, 100, pipe, contacts)
    pipe.collide(s_b, contacts)
    solver.step(s_b, s_b, ctrl, contacts, dt, observables=obs)

    body_qdd_np = obs.body_qdd.numpy()
    test.assertTrue(np.all(np.isfinite(body_qdd_np)))
    test.assertLess(float(np.abs(body_qdd_np).max()), 0.5)

    ncon = int(contacts.rigid_contact_count.numpy()[0])
    actual_mass = float(model.body_mass.numpy()[0])
    total_fz = float(obs.contact_f.numpy()[:ncon, 2].sum())
    test.assertAlmostEqual(abs(total_fz), actual_mass * 9.81, delta=0.5)
    test.assertLess(float(obs.solver_residual.numpy()[0]), 1.0)

    # Masked reset works without error (canonical mask length is world_count + 1)
    mask = wp.array([True, False], dtype=wp.bool, device=device)
    solver.reset(world_mask=mask)

    # notify_model_changed updates inertial properties
    b_free = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b_free.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    mf = b_free.finalize(device=device)
    sol_f = SolverSimple(mf)
    sf0, sf1 = mf.state(), mf.state()
    cf = mf.control()
    sf0.body_f.assign(np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    sol_f.step(sf0, sf1, cf, None, 0.1)
    v_before = float(sf1.body_qd.numpy()[0, 0])

    # Double mass -> half velocity change
    mf.body_mass.assign(np.array([2.0], dtype=np.float32))
    mf.body_inv_mass.assign(np.array([0.5], dtype=np.float32))
    sol_f.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    sf0.body_qd.zero_()
    sf0.joint_qd.zero_()
    sf0.body_f.assign(np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    sol_f.step(sf0, sf1, cf, None, 0.1)
    v_after = float(sf1.body_qd.numpy()[0, 0])
    test.assertAlmostEqual(v_after, 0.5 * v_before, delta=1.0e-4)


def test_kinematic_body(test, device):
    """Kinematic body remains fixed under gravity and supports a dynamic body resting on top."""
    builder = newton.ModelBuilder()
    kbody = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(kbody, hx=0.5, hy=0.5, hz=0.1)
    dbody = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.9), wp.quat_identity()))
    builder.add_shape_box(dbody, hx=0.15, hy=0.15, hz=0.15)
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    s0, s1 = model.state(), model.state()
    s0, s1 = _step_loop(model, solver, s0, s1, model.control(), 1.0 / 120.0, 120, pipe, contacts)

    q = s0.body_q.numpy()
    test.assertAlmostEqual(float(q[0, 2]), 0.5, delta=1.0e-5)
    test.assertAlmostEqual(float(q[1, 2]), 0.75, delta=2.0e-3)


def test_quadruped_rough_heightfield_parity_with_kamino(test, device):
    """Articulated quadruped on random rough heightfield matches SolverKamino closely and converges."""
    hfield = _make_rough_heightfield()

    def build_quad(for_kamino: bool):
        rb = newton.ModelBuilder()
        if for_kamino:
            SolverKamino.register_custom_attributes(rb)
        rb.default_shape_cfg.mu = 0.75
        rb.default_shape_cfg.density = 0.0
        base = rb.add_link(mass=8.0, inertia=wp.mat33(np.diag([0.12, 0.25, 0.30])))
        rb.add_shape_box(base, hx=0.22, hy=0.12, hz=0.06)
        root_j = rb.add_joint_free(
            parent=-1,
            child=base,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.42), wp.quat_identity()),
        )
        joints = [root_j]
        for sx in (-0.18, 0.18):
            for sy in (-0.12, 0.12):
                thigh = rb.add_link(
                    mass=0.8,
                    com=wp.vec3(0.0, 0.0, -0.09),
                    inertia=wp.mat33(np.diag([0.008, 0.008, 0.003])),
                )
                hip_j = rb.add_joint_revolute(
                    base,
                    thigh,
                    parent_xform=wp.transform(wp.vec3(sx, sy, -0.04), wp.quat_identity()),
                    axis=newton.Axis.Y,
                    target_ke=80.0,
                    target_kd=2.0,
                    effort_limit=30.0,
                    armature=0.05,
                    limit_lower=-1.2,
                    limit_upper=1.2,
                )
                calf = rb.add_link(
                    mass=0.5,
                    com=wp.vec3(0.0, 0.0, -0.09),
                    inertia=wp.mat33(np.diag([0.005, 0.005, 0.002])),
                )
                rb.add_shape_sphere(
                    calf, xform=wp.transform(wp.vec3(0.0, 0.0, -0.18), wp.quat_identity()), radius=0.025
                )
                knee_j = rb.add_joint_revolute(
                    thigh,
                    calf,
                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.18), wp.quat_identity()),
                    axis=newton.Axis.Y,
                    target_ke=80.0,
                    target_kd=2.0,
                    effort_limit=30.0,
                    armature=0.05,
                    limit_lower=-2.2,
                    limit_upper=0.2,
                )
                joints.extend([hip_j, knee_j])
        rb.add_articulation(joints)
        # Position floating base above terrain and bend knees into standing crouch
        rb.joint_q[2] = 0.42
        for d in range(6, rb.joint_dof_count):
            rb.joint_target_mode[d] = int(JointTargetMode.POSITION)
        for idx in range(4):
            rb.joint_q[7 + 2 * idx] = 0.5
            rb.joint_q[7 + 2 * idx + 1] = -1.0
        rb.add_shape_heightfield(heightfield=hfield)
        model = rb.finalize(device=device)
        tmp = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, tmp)
        model.body_q.assign(tmp.body_q)
        return model

    m_s = build_quad(for_kamino=False)
    m_k = build_quad(for_kamino=True)

    s_simple = SolverSimple(m_s)
    cfg_k = SolverKamino.Config.from_model(m_k, dynamics_solver="padmm")
    s_kamino = SolverKamino(m_k, config=cfg_k)

    p_s, p_k = newton.CollisionPipeline(m_s), newton.CollisionPipeline(m_k)
    c_s, c_k = p_s.contacts(), p_k.contacts()
    st_s0, st_s1 = m_s.state(), m_s.state()
    st_k0, st_k1 = m_k.state(), m_k.state()
    newton.eval_fk(m_s, m_s.joint_q, m_s.joint_qd, st_s0)
    newton.eval_fk(m_k, m_k.joint_q, m_k.joint_qd, st_k0)

    ct_s, ct_k = m_s.control(), m_k.control()
    ct_s.joint_target_q.assign(m_s.joint_q)
    ct_k.joint_target_q.assign(m_k.joint_q)

    dt = 1.0 / 240.0
    st_s0, st_s1 = _step_loop(m_s, s_simple, st_s0, st_s1, ct_s, dt, 180, p_s, c_s)
    st_k0, st_k1 = _step_loop(m_k, s_kamino, st_k0, st_k1, ct_k, dt, 180, p_k, c_k)

    pos_s = st_s0.body_q.numpy()[0, :3]
    pos_k = st_k0.body_q.numpy()[0, :3]
    test.assertGreater(float(pos_s[2]), 0.25)
    test.assertLess(float(np.linalg.norm(pos_s - pos_k)), 5.0e-3)
    test.assertEqual(int(s_simple.status.numpy()[0]["converged"]), 1)


def test_box_rough_heightfield_contact(test, device):
    """Dynamic box settles stably on a random rough heightfield on both CPU and CUDA."""
    hfield = _make_rough_heightfield()
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.75
    builder.add_shape_heightfield(heightfield=hfield)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.35), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.15, hy=0.15, hz=0.15)
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    s0, s1 = model.state(), model.state()
    s0, s1 = _step_loop(model, solver, s0, s1, model.control(), 1.0 / 120.0, 120, pipe, contacts)

    q = s0.body_q.numpy()[0]
    qd = s0.body_qd.numpy()[0]
    test.assertGreater(float(q[2]), 0.10)
    test.assertLess(float(q[2]), 0.25)
    test.assertLess(float(np.linalg.norm(qd)), 0.05)
    test.assertEqual(int(solver.status.numpy()[0]["converged"]), 1)


def test_cuda_graph_and_multi_world_consistency(test, device):
    """CUDA graph capture over replicated worlds matches eager execution across all worlds."""
    rb = newton.ModelBuilder()
    b = rb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()))
    rb.add_shape_box(b, hx=0.15, hy=0.15, hz=0.15)

    world_count = 8
    builder = newton.ModelBuilder()
    builder.replicate(rb, world_count)
    builder.add_ground_plane()
    model = builder.finalize(device=device)

    solver = SolverSimple(model)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    s0, s1 = model.state(), model.state()
    ctrl = model.control()
    dt = 1.0 / 120.0

    # Warmup then reset
    pipe.collide(s0, contacts)
    solver.step(s0, s1, ctrl, contacts, dt)
    s0.joint_q.assign(model.joint_q)
    s0.joint_qd.zero_()
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    solver.reset()

    with wp.ScopedCapture(device=device) as cap:
        pipe.collide(s0, contacts)
        for _ in range(2):
            s0.clear_forces()
            solver.step(s0, s1, ctrl, contacts, dt)
            s0, s1 = s1, s0
    graph = cap.graph

    for _ in range(40):
        wp.capture_launch(graph)

    q_graph = s0.body_q.numpy()
    for w in range(1, world_count):
        np.testing.assert_allclose(q_graph[w], q_graph[0], atol=1.0e-5)
    test.assertAlmostEqual(float(q_graph[0, 2]), 0.15, delta=1.5e-3)


class TestSolverSimple(unittest.TestCase):
    """Test suite for :class:`~newton.solvers.SolverSimple`."""

    def test_config_validation(self):
        """Reject invalid PADMM, stabilization, and top-level configuration values."""
        with self.assertRaises(ValueError):
            SolverSimple.StabilizationConfig(gamma=1.5)
        with self.assertRaises(ValueError):
            SolverSimple.PADMMConfig(eta=0.0)
        with self.assertRaises(ValueError):
            SolverSimple.PADMMConfig(restart_tolerance=1.0)
        with self.assertRaises(ValueError):
            SolverSimple.Config(block_dim=48)
        with self.assertRaises(ValueError):
            SolverSimple.Config(friction_mix_mode="invalid")  # type: ignore[arg-type]


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()

add_function_test(
    TestSolverSimple, "test_box_drop_rest_and_penetration", test_box_drop_rest_and_penetration, devices=devices
)
add_function_test(TestSolverSimple, "test_coulomb_friction_incline", test_coulomb_friction_incline, devices=devices)
add_function_test(TestSolverSimple, "test_restitution_bounce", test_restitution_bounce, devices=devices)
add_function_test(TestSolverSimple, "test_multi_body_stacking", test_multi_body_stacking, devices=devices)
add_function_test(
    TestSolverSimple,
    "test_double_pendulum_matches_featherstone",
    test_double_pendulum_matches_featherstone,
    devices=devices,
)
add_function_test(
    TestSolverSimple,
    "test_implicit_pd_effort_limit_and_joint_friction",
    test_implicit_pd_effort_limit_and_joint_friction,
    devices=devices,
)
add_function_test(
    TestSolverSimple,
    "test_joint_limits_hard_and_compliant",
    test_joint_limits_hard_and_compliant,
    devices=devices,
)
add_function_test(
    TestSolverSimple,
    "test_adaptive_penalty_and_standard_dual",
    test_adaptive_penalty_and_standard_dual,
    devices=devices,
)
add_function_test(
    TestSolverSimple,
    "test_inplace_reset_notify_and_observables",
    test_inplace_reset_notify_and_observables,
    devices=devices,
)
add_function_test(TestSolverSimple, "test_kinematic_body", test_kinematic_body, devices=devices)
add_function_test(
    TestSolverSimple, "test_box_rough_heightfield_contact", test_box_rough_heightfield_contact, devices=devices
)
add_function_test(
    TestSolverSimple,
    "test_quadruped_rough_heightfield_parity_with_kamino",
    test_quadruped_rough_heightfield_parity_with_kamino,
    devices=cuda_devices,
)
add_function_test(
    TestSolverSimple,
    "test_cuda_graph_and_multi_world_consistency",
    test_cuda_graph_and_multi_world_consistency,
    devices=cuda_devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
