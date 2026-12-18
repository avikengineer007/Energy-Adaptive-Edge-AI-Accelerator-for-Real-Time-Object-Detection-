"""Hardware Abstraction Layer (HAL) interfaces and device profiles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class ProcessorTarget(str, Enum):
    CPU = "cpu"
    GPU = "gpu"
    NPU = "npu"


@dataclass(frozen=True)
class DeviceProfile:
    """Hardware capabilities and analytical power/thermal parameters for a target device."""

    name: str
    supported_processors: tuple[ProcessorTarget, ...]
    idle_power_w: float
    cpu_peak_power_w: float
    gpu_peak_power_w: float
    npu_peak_power_w: float
    cpu_peak_gflops: float
    gpu_peak_gflops: float
    npu_peak_gflops: float
    max_clock_mhz: int
    thermal_throttle_temp_c: float = 85.0
    ambient_temp_c: float = 35.0
    thermal_resistance_c_per_w: float = 0.85


DEVICE_PROFILES: dict[str, DeviceProfile] = {
    "rtx5050_laptop": DeviceProfile(
        name="rtx5050_laptop",
        supported_processors=(ProcessorTarget.CPU, ProcessorTarget.GPU),
        idle_power_w=6.5,
        cpu_peak_power_w=35.0,
        gpu_peak_power_w=85.0,
        npu_peak_power_w=0.0,
        cpu_peak_gflops=320.0,
        gpu_peak_gflops=11500.0,
        npu_peak_gflops=0.0,
        max_clock_mhz=2550,
        thermal_throttle_temp_c=85.0,
    ),
    "jetson_orin_nano": DeviceProfile(
        name="jetson_orin_nano",
        supported_processors=(ProcessorTarget.CPU, ProcessorTarget.GPU),
        idle_power_w=2.5,
        cpu_peak_power_w=7.0,
        gpu_peak_power_w=15.0,
        npu_peak_power_w=0.0,
        cpu_peak_gflops=120.0,
        gpu_peak_gflops=2500.0,
        npu_peak_gflops=0.0,
        max_clock_mhz=1020,
        thermal_throttle_temp_c=80.0,
    ),
    "rpi5_npu": DeviceProfile(
        name="rpi5_npu",
        supported_processors=(ProcessorTarget.CPU, ProcessorTarget.NPU),
        idle_power_w=1.8,
        cpu_peak_power_w=8.0,
        gpu_peak_power_w=0.0,
        npu_peak_power_w=5.0,
        cpu_peak_gflops=80.0,
        gpu_peak_gflops=0.0,
        npu_peak_gflops=1800.0,
        max_clock_mhz=2400,
        thermal_throttle_temp_c=75.0,
    ),
}


@dataclass(frozen=True)
class TelemetrySample:
    """Point-in-time power, clock, thermal, and utilization telemetry."""

    timestamp_s: float
    power_w: float
    clock_mhz: int
    temperature_c: float
    utilization_pct: float
    thermal_throttled: bool
    processor_target: ProcessorTarget


class HardwareBackend(ABC):
    """Abstract interface for power knobs and telemetry sensors."""

    @property
    @abstractmethod
    def profile(self) -> DeviceProfile:
        """Return the active device profile."""

    @abstractmethod
    def supported_processors(self) -> Sequence[ProcessorTarget]:
        """Return processors available on this backend."""

    @abstractmethod
    def set_processor_target(self, target: ProcessorTarget) -> ProcessorTarget:
        """Select active processor target (falls back cleanly if unavailable)."""

    @abstractmethod
    def set_clock_level(self, level: float) -> float:
        """Set normalized DVFS clock level in [0.1, 1.0]."""

    @abstractmethod
    def record_workload(
        self,
        gflops: float,
        duration_ms: float,
        target: ProcessorTarget | None = None,
        clock_level: float | None = None,
    ) -> TelemetrySample:
        """Update hardware state for an executed frame/window and return telemetry."""

    @abstractmethod
    def sample_telemetry(self) -> TelemetrySample:
        """Read current telemetry sample."""

    @abstractmethod
    def reset(self) -> None:
        """Reset backend state for a fresh reproducible run."""
