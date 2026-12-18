"""Controller package exports and factory."""

from __future__ import annotations

from typing import Any

from .base import BaseController, ControllerState
from .baselines import (
    AlwaysMaxQualityBaseline,
    DVFSOnlyBaseline,
    EarlyExitOnlyBaseline,
    FrameSkipOnlyBaseline,
    OSDefaultGovernorBaseline,
    StaticLowPowerBaseline,
)
from .t0_governor import T0RuleGovernor
from .t1_bandit import T1ContextualBandit
from .t2_rl_safety import T2RLSafetyController


def create_controller(name: str, config: dict[str, Any] | None = None) -> BaseController:
    """Instantiate a controller or baseline by name."""
    cfg = config or {}
    ctrl_cfg = cfg.get("controller", {})
    seed = int(cfg.get("seed", 42))
    key = name.lower()

    if key in ("t0", "t0_rule_hysteresis"):
        return T0RuleGovernor(**ctrl_cfg.get("t0", {}))
    if key in ("t1", "t1_linucb_bandit"):
        return T1ContextualBandit(seed=seed, **ctrl_cfg.get("t1", {}))
    if key in ("t2", "t2_rl_safety"):
        return T2RLSafetyController(seed=seed, **ctrl_cfg.get("t2", {}))
    if key in ("always_max", "always_max_quality"):
        return AlwaysMaxQualityBaseline()
    if key in ("static_low", "static_low_power"):
        return StaticLowPowerBaseline()
    if key in ("os_default", "os_default_governor"):
        return OSDefaultGovernorBaseline()
    if key == "frame_skip_only":
        return FrameSkipOnlyBaseline()
    if key == "dvfs_only":
        return DVFSOnlyBaseline()
    if key == "early_exit_only":
        return EarlyExitOnlyBaseline()
    raise ValueError(f"Unknown controller: {name}")


ALL_CONTROLLERS = [
    "t0",
    "t1",
    "t2",
    "always_max",
    "static_low",
    "os_default",
    "frame_skip_only",
    "dvfs_only",
    "early_exit_only",
]

__all__ = [
    "ALL_CONTROLLERS",
    "AlwaysMaxQualityBaseline",
    "BaseController",
    "ControllerState",
    "DVFSOnlyBaseline",
    "EarlyExitOnlyBaseline",
    "FrameSkipOnlyBaseline",
    "OSDefaultGovernorBaseline",
    "StaticLowPowerBaseline",
    "T0RuleGovernor",
    "T1ContextualBandit",
    "T2RLSafetyController",
    "create_controller",
]
