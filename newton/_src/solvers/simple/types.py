# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp device structs and enums for :class:`~newton.solvers.SolverSimple`."""

from __future__ import annotations

import math

import warp as wp

from .config import SimplePADMMConfig, SimpleStabilizationConfig

__all__ = [
    "DUAL_RESIDUAL_DELASSUS",
    "DUAL_RESIDUAL_STANDARD",
    "PENALTY_UPDATE_BALANCED",
    "PENALTY_UPDATE_FIXED",
    "SimplePADMMConfigStruct",
    "SimplePADMMStatus",
    "SimpleStabilizationStruct",
    "make_padmm_config_struct",
    "make_stabilization_struct",
]

DUAL_RESIDUAL_STANDARD = 0
DUAL_RESIDUAL_DELASSUS = 1

PENALTY_UPDATE_FIXED = 0
PENALTY_UPDATE_BALANCED = 1

FLOAT32_EPS = 1.1920929e-7
FLOAT32_MAX = 3.4028235e38


@wp.struct
class SimpleStabilizationStruct:
    """On-device constraint stabilization and compliance parameters."""

    beta: wp.float32
    gamma: wp.float32
    delta: wp.float32
    limit_recovery_time: wp.float32
    limit_recovery_speed: wp.float32
    contact_recovery_time: wp.float32
    contact_recovery_speed: wp.float32
    contact_compliance: wp.int32
    limit_compliance: wp.int32


@wp.struct
class SimplePADMMConfigStruct:
    """On-device configuration parameters for Simple's Proximal-ADMM solver."""

    primal_tolerance: wp.float32
    dual_tolerance: wp.float32
    contact_primal_relative_tolerance: wp.float32
    dual_residual_mode: wp.int32
    eta: wp.float32
    rho_0: wp.float32
    rho_min: wp.float32
    rho_max: wp.float32
    penalty_update_method: wp.int32
    penalty_update_freq: wp.int32
    alpha: wp.float32
    tau: wp.float32
    max_iterations: wp.int32
    use_acceleration: wp.int32
    restart_tolerance: wp.float32
    a_0: wp.float32
    preconditioning: wp.int32
    warmstart_scale: wp.float32


@wp.struct
class SimplePADMMStatus:
    """Per-world terminal status reported by Simple's PADMM solver."""

    converged: wp.int32
    """1 if primal and dual tolerances were met, 0 otherwise."""

    iterations: wp.int32
    """Number of PADMM iterations executed."""

    r_p: wp.float32
    """Terminal infinity-norm primal residual [N·s or N·m·s]."""

    r_d: wp.float32
    """Terminal infinity-norm dual residual [m/s or rad/s]."""

    num_restarts: wp.int32
    """Number of Nesterov acceleration restarts during the solve."""

    num_rho_updates: wp.int32
    """Number of adaptive penalty updates during the solve."""

    rho: wp.float32
    """Final augmented Lagrangian penalty parameter."""


def make_stabilization_struct(cfg: SimpleStabilizationConfig) -> SimpleStabilizationStruct:
    """Convert :class:`SimpleStabilizationConfig` to its on-device Warp struct."""
    s = SimpleStabilizationStruct()
    s.beta = wp.float32(cfg.beta)
    s.gamma = wp.float32(cfg.gamma)
    s.delta = wp.float32(cfg.delta)
    s.limit_recovery_time = wp.float32(-1.0 if cfg.limit_recovery_time is None else cfg.limit_recovery_time)
    s.limit_recovery_speed = wp.float32(
        FLOAT32_MAX if math.isinf(cfg.limit_recovery_speed) else cfg.limit_recovery_speed
    )
    s.contact_recovery_time = wp.float32(-1.0 if cfg.contact_recovery_time is None else cfg.contact_recovery_time)
    s.contact_recovery_speed = wp.float32(
        FLOAT32_MAX if math.isinf(cfg.contact_recovery_speed) else cfg.contact_recovery_speed
    )
    s.contact_compliance = wp.int32(1 if cfg.contact_compliance else 0)
    s.limit_compliance = wp.int32(1 if cfg.limit_compliance else 0)
    return s


def make_padmm_config_struct(cfg: SimplePADMMConfig) -> SimplePADMMConfigStruct:
    """Convert :class:`SimplePADMMConfig` to its on-device Warp struct."""
    s = SimplePADMMConfigStruct()
    s.primal_tolerance = wp.float32(cfg.primal_tolerance)
    s.dual_tolerance = wp.float32(cfg.dual_tolerance)
    s.contact_primal_relative_tolerance = wp.float32(cfg.contact_primal_relative_tolerance)
    s.dual_residual_mode = wp.int32(
        DUAL_RESIDUAL_DELASSUS if cfg.dual_residual_mode == "delassus" else DUAL_RESIDUAL_STANDARD
    )
    s.eta = wp.float32(cfg.eta)
    s.rho_0 = wp.float32(cfg.rho_0)
    s.rho_min = wp.float32(cfg.rho_min)
    s.rho_max = wp.float32(cfg.rho_max)
    s.penalty_update_method = wp.int32(
        PENALTY_UPDATE_BALANCED if cfg.penalty_update_method == "balanced" else PENALTY_UPDATE_FIXED
    )
    s.penalty_update_freq = wp.int32(cfg.penalty_update_freq)
    s.alpha = wp.float32(cfg.alpha)
    s.tau = wp.float32(cfg.tau)
    s.max_iterations = wp.int32(cfg.max_iterations)
    s.use_acceleration = wp.int32(1 if cfg.use_acceleration else 0)
    s.restart_tolerance = wp.float32(cfg.restart_tolerance)
    s.a_0 = wp.float32(cfg.a_0)
    s.preconditioning = wp.int32(1 if cfg.preconditioning else 0)
    s.warmstart_scale = wp.float32(cfg.warmstart_scale)
    return s
