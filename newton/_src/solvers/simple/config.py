# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Configuration containers for :class:`~newton.solvers.SolverSimple`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "SimplePADMMConfig",
    "SimpleSolverConfig",
    "SimpleStabilizationConfig",
]


@dataclass
class SimpleStabilizationConfig:
    """Constraint stabilization and compliance parameters for :class:`~newton.solvers.SolverSimple`."""

    beta: float = 0.01
    """Baumgarte stabilization factor for unilateral joint limits, in ``[0, 1]``."""

    gamma: float = 0.01
    """Baumgarte stabilization factor for unilateral contacts, in ``[0, 1]``."""

    delta: float = 1.0e-6
    """Contact penetration dead-zone [m] below which no stabilization bias is applied."""

    limit_recovery_time: float | None = field(default=None, kw_only=True)
    """Optional global recovery time [s] for joint limits; ``None`` uses ``beta / dt``."""

    limit_recovery_speed: float = field(default=math.inf, kw_only=True)
    """Maximum positional recovery speed [m/s or rad/s] for joint limits."""

    contact_recovery_time: float | None = field(default=None, kw_only=True)
    """Optional global recovery time [s] for contacts; ``None`` uses ``gamma / dt``."""

    contact_recovery_speed: float = field(default=math.inf, kw_only=True)
    """Maximum normal penetration recovery speed [m/s] for contacts."""

    contact_compliance: bool = field(default=False, kw_only=True)
    """Whether to use shape/contact stiffness and damping as an implicit compliant contact law."""

    limit_compliance: bool = field(default=False, kw_only=True)
    """Whether to use ``Model.joint_limit_ke`` and ``Model.joint_limit_kd`` as implicit compliant limits."""

    cull_unreachable_contacts: bool = field(default=True, kw_only=True)
    """Whether to cull speculative contacts that cannot close their gap within the time step."""

    def validate(self) -> None:
        """Validate stabilization parameters."""
        if not math.isfinite(self.beta) or not (0.0 <= self.beta <= 1.0):
            raise ValueError(f"Invalid beta: {self.beta}. Must be in [0.0, 1.0].")
        if not math.isfinite(self.gamma) or not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"Invalid gamma: {self.gamma}. Must be in [0.0, 1.0].")
        if not math.isfinite(self.delta) or self.delta < 0.0:
            raise ValueError(f"Invalid delta: {self.delta}. Must be non-negative.")
        if self.limit_recovery_time is not None and (
            not math.isfinite(self.limit_recovery_time) or self.limit_recovery_time < 0.0
        ):
            raise ValueError(f"Invalid limit_recovery_time: {self.limit_recovery_time}.")
        if self.contact_recovery_time is not None and (
            not math.isfinite(self.contact_recovery_time) or self.contact_recovery_time < 0.0
        ):
            raise ValueError(f"Invalid contact_recovery_time: {self.contact_recovery_time}.")
        if math.isnan(self.limit_recovery_speed) or self.limit_recovery_speed < 0.0:
            raise ValueError(f"Invalid limit_recovery_speed: {self.limit_recovery_speed}.")
        if math.isnan(self.contact_recovery_speed) or self.contact_recovery_speed < 0.0:
            raise ValueError(f"Invalid contact_recovery_speed: {self.contact_recovery_speed}.")

    def __post_init__(self) -> None:
        self.validate()


@dataclass
class SimplePADMMConfig:
    """Configuration for Simple's Proximal-ADMM (PADMM) NCP constraint solver."""

    primal_tolerance: float = 1.0e-6
    """Absolute infinity-norm primal residual tolerance [N·s or N·m·s]."""

    dual_tolerance: float = 1.0e-6
    """Absolute infinity-norm dual residual tolerance [m/s or rad/s]."""

    contact_primal_relative_tolerance: float = 3.0e-7
    """Relative primal tolerance factor on contact dual velocity magnitude for float32 robustness."""

    dual_residual_mode: Literal["delassus", "standard"] = "delassus"
    """Dual residual definition: ``"delassus"`` (``P^-1 D (x - x_p)``) or ``"standard"``."""

    eta: float = 1.0e-5
    """Proximal regularization parameter added to the preconditioned Delassus diagonal."""

    rho_0: float = 1.0
    """Initial augmented Lagrangian penalty parameter in preconditioned coordinates."""

    rho_min: float = 1.0e-5
    """Minimum augmented Lagrangian penalty parameter when adaptive penalty updates are enabled."""

    rho_max: float = 1.0e4
    """Maximum augmented Lagrangian penalty parameter when adaptive penalty updates are enabled."""

    penalty_update_method: Literal["fixed", "balanced"] = "fixed"
    """Penalty update strategy: ``"fixed"`` (single Cholesky factorization) or ``"balanced"``."""

    penalty_update_freq: int = 10
    """Iteration interval between adaptive penalty checks when ``penalty_update_method="balanced"``."""

    alpha: float = 10.0
    """Primal-to-dual residual ratio threshold triggering adaptive penalty rescaling."""

    tau: float = 1.5
    """Multiplicative factor for adaptive penalty updates."""

    max_iterations: int = 200
    """Maximum PADMM iterations per time step."""

    use_acceleration: bool = True
    """Enable Nesterov acceleration with Goldstein adaptive restarts."""

    restart_tolerance: float = 0.999
    """Combined residual decay factor for Nesterov acceleration restarts, in ``[0, 1)``."""

    a_0: float = 1.0
    """Initial Nesterov momentum sequence value."""

    preconditioning: bool = True
    """Enable block-isotropic diagonal Delassus preconditioning."""

    warmstart: bool = True
    """Enable warm-starting of contact, limit, and bounded joint constraint reactions."""

    warmstart_scale: float = 0.9
    """Scaling applied to warm-started constraint impulses, in ``[0, 1]``."""

    warmstart_position_tolerance: float = 0.02
    """Maximum world-space distance [m] to match a previous-step contact for warm-starting."""

    def validate(self) -> None:
        """Validate PADMM parameters."""
        if self.primal_tolerance < 0.0:
            raise ValueError(f"Invalid primal_tolerance: {self.primal_tolerance}.")
        if self.dual_tolerance < 0.0:
            raise ValueError(f"Invalid dual_tolerance: {self.dual_tolerance}.")
        if self.contact_primal_relative_tolerance < 0.0:
            raise ValueError(f"Invalid contact_primal_relative_tolerance: {self.contact_primal_relative_tolerance}.")
        if self.dual_residual_mode not in ("delassus", "standard"):
            raise ValueError(f"Invalid dual_residual_mode: {self.dual_residual_mode!r}.")
        if self.eta <= 0.0:
            raise ValueError(f"Invalid eta: {self.eta}. Must be > 0.")
        if self.rho_0 <= 0.0:
            raise ValueError(f"Invalid rho_0: {self.rho_0}. Must be > 0.")
        if self.rho_min <= 0.0 or self.rho_max < self.rho_min:
            raise ValueError(f"Invalid rho bounds: [{self.rho_min}, {self.rho_max}].")
        if self.penalty_update_method not in ("fixed", "balanced"):
            raise ValueError(f"Invalid penalty_update_method: {self.penalty_update_method!r}.")
        if self.penalty_update_freq < 0:
            raise ValueError(f"Invalid penalty_update_freq: {self.penalty_update_freq}.")
        if self.alpha <= 1.0:
            raise ValueError(f"Invalid alpha: {self.alpha}. Must be > 1.")
        if self.tau <= 1.0:
            raise ValueError(f"Invalid tau: {self.tau}. Must be > 1.")
        if self.max_iterations <= 0:
            raise ValueError(f"Invalid max_iterations: {self.max_iterations}. Must be > 0.")
        if not (0.0 <= self.restart_tolerance < 1.0):
            raise ValueError(f"Invalid restart_tolerance: {self.restart_tolerance}. Must be in [0, 1).")
        if self.a_0 <= 0.0:
            raise ValueError(f"Invalid a_0: {self.a_0}. Must be > 0.")
        if not (0.0 <= self.warmstart_scale <= 1.0):
            raise ValueError(f"Invalid warmstart_scale: {self.warmstart_scale}. Must be in [0, 1].")
        if self.warmstart_position_tolerance < 0.0:
            raise ValueError(f"Invalid warmstart_position_tolerance: {self.warmstart_position_tolerance}.")

    def __post_init__(self) -> None:
        self.validate()


@dataclass
class SimpleSolverConfig:
    """Top-level configuration container for :class:`~newton.solvers.SolverSimple`."""

    padmm: SimplePADMMConfig = field(default_factory=SimplePADMMConfig)
    """Proximal-ADMM solver settings."""

    stabilization: SimpleStabilizationConfig = field(default_factory=SimpleStabilizationConfig)
    """Contact and joint-limit stabilization and compliance settings."""

    enable_joint_limits: bool = True
    """Whether to enforce finite joint position limits as unilateral NCP constraints."""

    enable_joint_friction: bool = True
    """Whether to enforce nonzero ``Model.joint_friction`` as box-bounded Coulomb friction constraints."""

    joint_friction_threshold: float = 1.0e-4
    """Minimum ``Model.joint_friction`` [N or N·m] required to emit a bounded friction constraint row."""

    enable_effort_limits: bool = True
    """Whether to enforce finite ``Model.joint_effort_limit`` on implicit PD actuators."""

    effort_limit_threshold: float = 1.0e5
    """Upper threshold [N or N·m] below which ``Model.joint_effort_limit`` is treated as finite."""

    friction_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "average"
    """Material mixing rule for contact friction coefficients."""

    restitution_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "min"
    """Material mixing rule for contact restitution coefficients."""

    max_contacts_per_world: int | None = None
    """Optional override for per-world contact buffer capacity. ``None`` derives capacity from the model."""

    block_dim: int = 32
    """CUDA thread-block size used by block-per-world dynamics, Delassus, and PADMM kernels."""

    def validate(self) -> None:
        """Validate all nested configuration fields."""
        self.padmm.validate()
        self.stabilization.validate()
        valid_mix = ("average", "multiply", "max", "min", "geometric_average")
        if self.friction_mix_mode not in valid_mix:
            raise ValueError(f"Invalid friction_mix_mode: {self.friction_mix_mode!r}.")
        if self.restitution_mix_mode not in valid_mix:
            raise ValueError(f"Invalid restitution_mix_mode: {self.restitution_mix_mode!r}.")
        if self.max_contacts_per_world is not None and self.max_contacts_per_world < 0:
            raise ValueError(f"Invalid max_contacts_per_world: {self.max_contacts_per_world}.")
        if self.block_dim <= 0 or (self.block_dim & (self.block_dim - 1)) != 0:
            raise ValueError(f"Invalid block_dim: {self.block_dim}. Must be a positive power of two.")

    def __post_init__(self) -> None:
        self.validate()
