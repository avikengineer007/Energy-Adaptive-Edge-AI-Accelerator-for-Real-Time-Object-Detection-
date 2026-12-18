"""Simulated analytical power, DVFS, and thermal HAL backend."""

from __future__ import annotations

import numpy as np

from .base import (
    DEVICE_PROFILES,
    DeviceProfile,
    HardwareBackend,
    ProcessorTarget,
    TelemetrySample,
)


class SimulatedBackend(HardwareBackend):
    """Deterministic analytical power and RC thermal model for offline end-to-end runs."""

    def __init__(
        self,
        profile_name: str = "rtx5050_laptop",
        seed: int = 42,
        noise_std_w: float = 0.15,
    ) -> None:
        if profile_name not in DEVICE_PROFILES:
            raise ValueError(f"Unknown device profile: {profile_name}")
        self._profile: DeviceProfile = DEVICE_PROFILES[profile_name]
        self._seed = seed
        self._noise_std_w = noise_std_w
        self._rng = np.random.default_rng(seed)
        self._target: ProcessorTarget = self._profile.supported_processors[-1]
        self._clock_level: float = 1.0
        self._temp_c: float = self._profile.ambient_temp_c
        self._time_s: float = 0.0
        self._last_sample = TelemetrySample(
            timestamp_s=0.0,
            power_w=self._profile.idle_power_w,
            clock_mhz=int(self._profile.max_clock_mhz * self._clock_level),
            temperature_c=self._temp_c,
            utilization_pct=0.0,
            thermal_throttled=False,
            processor_target=self._target,
        )

    @property
    def profile(self) -> DeviceProfile:
        return self._profile

    def supported_processors(self) -> tuple[ProcessorTarget, ...]:
        return self._profile.supported_processors

    def set_processor_target(self, target: ProcessorTarget) -> ProcessorTarget:
        if target in self._profile.supported_processors:
            self._target = target
        else:
            # Graceful fallback to highest-efficiency available target
            self._target = self._profile.supported_processors[0]
        return self._target

    def set_clock_level(self, level: float) -> float:
        self._clock_level = float(np.clip(level, 0.25, 1.0))
        return self._clock_level

    def _peak_power_and_gflops(self, target: ProcessorTarget) -> tuple[float, float]:
        if target == ProcessorTarget.GPU:
            return self._profile.gpu_peak_power_w, self._profile.gpu_peak_gflops
        if target == ProcessorTarget.NPU:
            return self._profile.npu_peak_power_w, self._profile.npu_peak_gflops
        return self._profile.cpu_peak_power_w, self._profile.cpu_peak_gflops

    def record_workload(
        self,
        gflops: float,
        duration_ms: float,
        target: ProcessorTarget | None = None,
        clock_level: float | None = None,
    ) -> TelemetrySample:
        if target is not None:
            self.set_processor_target(target)
        if clock_level is not None:
            self.set_clock_level(clock_level)

        dt_s = max(duration_ms, 0.1) / 1000.0
        self._time_s += dt_s

        # Thermal throttling reduces effective clock if above threshold
        throttled = self._temp_c >= self._profile.thermal_throttle_temp_c
        effective_clock = self._clock_level * (0.80 if throttled else 1.0)

        peak_p, peak_gflops = self._peak_power_and_gflops(self._target)
        available_gflops = max(peak_gflops * effective_clock * dt_s, 1e-6)
        util = float(np.clip(gflops / available_gflops, 0.0, 1.0))

        # Analytical DVFS power: P = P_idle + P_dyn * f^2.2 * util
        dynamic_p = peak_p * (effective_clock ** 2.2) * (0.20 + 0.80 * util)
        noise = float(self._rng.normal(0.0, self._noise_std_w)) if self._noise_std_w > 0 else 0.0
        power_w = max(0.5, self._profile.idle_power_w + dynamic_p + noise)

        # First-order RC thermal update (tau ~ 15 s)
        steady_temp = self._profile.ambient_temp_c + (
            (power_w - self._profile.idle_power_w) * self._profile.thermal_resistance_c_per_w
        )
        alpha = float(1.0 - np.exp(-dt_s / 15.0))
        self._temp_c = self._temp_c + alpha * (steady_temp - self._temp_c)

        sample = TelemetrySample(
            timestamp_s=self._time_s,
            power_w=power_w,
            clock_mhz=int(self._profile.max_clock_mhz * effective_clock),
            temperature_c=float(self._temp_c),
            utilization_pct=util * 100.0,
            thermal_throttled=throttled,
            processor_target=self._target,
        )
        self._last_sample = sample
        return sample

    def sample_telemetry(self) -> TelemetrySample:
        return self._last_sample

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._target = self._profile.supported_processors[-1]
        self._clock_level = 1.0
        self._temp_c = self._profile.ambient_temp_c
        self._time_s = 0.0
        self._last_sample = TelemetrySample(
            timestamp_s=0.0,
            power_w=self._profile.idle_power_w,
            clock_mhz=int(self._profile.max_clock_mhz * self._clock_level),
            temperature_c=self._temp_c,
            utilization_pct=0.0,
            thermal_throttled=False,
            processor_target=self._target,
        )
