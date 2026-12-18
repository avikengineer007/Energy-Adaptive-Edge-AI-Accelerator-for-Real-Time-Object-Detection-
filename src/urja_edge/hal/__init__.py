"""HAL package exports and factory."""

from __future__ import annotations

from typing import Any

from .base import DEVICE_PROFILES, DeviceProfile, HardwareBackend, ProcessorTarget, TelemetrySample
from .nvml_backend import NVMLBackend
from .simulated import SimulatedBackend


def create_backend(config: dict[str, Any]) -> HardwareBackend:
    """Instantiate either the simulated or NVML HAL backend from config."""
    sys_cfg = config.get("system", {})
    hal_cfg = config.get("hal", {})
    backend_name = sys_cfg.get("backend", "simulated").lower()
    profile_name = sys_cfg.get("device_profile", "rtx5050_laptop")
    seed = int(config.get("seed", 42))

    if backend_name == "nvml":
        return NVMLBackend(
            device_index=int(hal_cfg.get("nvml_device_index", 0)),
            profile_name=profile_name,
        )
    return SimulatedBackend(profile_name=profile_name, seed=seed)


__all__ = [
    "DEVICE_PROFILES",
    "DeviceProfile",
    "HardwareBackend",
    "NVMLBackend",
    "ProcessorTarget",
    "SimulatedBackend",
    "TelemetrySample",
    "create_backend",
]
