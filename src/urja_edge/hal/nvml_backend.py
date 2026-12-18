"""Real hardware HAL backend using NVML (pynvml) with nvidia-smi fallback."""

from __future__ import annotations

import subprocess
import time

from .base import (
    DEVICE_PROFILES,
    DeviceProfile,
    HardwareBackend,
    ProcessorTarget,
    TelemetrySample,
)


class NVMLBackend(HardwareBackend):
    """Real GPU telemetry backend via pynvml or nvidia-smi."""

    def __init__(self, device_index: int = 0, profile_name: str = "rtx5050_laptop") -> None:
        if profile_name not in DEVICE_PROFILES:
            raise ValueError(f"Unknown device profile: {profile_name}")
        self._profile = DEVICE_PROFILES[profile_name]
        self._device_index = device_index
        self._target = ProcessorTarget.GPU
        self._clock_level = 1.0
        self._start_time = time.perf_counter()
        self._pynvml = None
        self._handle = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            self._pynvml = pynvml
        except Exception:
            self._pynvml = None
            self._handle = None

    @property
    def profile(self) -> DeviceProfile:
        return self._profile

    def supported_processors(self) -> tuple[ProcessorTarget, ...]:
        return self._profile.supported_processors

    def set_processor_target(self, target: ProcessorTarget) -> ProcessorTarget:
        if target in self._profile.supported_processors:
            self._target = target
        else:
            self._target = ProcessorTarget.CPU
        return self._target

    def set_clock_level(self, level: float) -> float:
        self._clock_level = max(0.25, min(1.0, float(level)))
        if self._pynvml is not None and self._handle is not None:
            try:
                max_clk = self._profile.max_clock_mhz
                target_clk = int(max_clk * self._clock_level)
                # Requires elevated privileges on Windows; ignore permission errors gracefully.
                self._pynvml.nvmlDeviceSetGpuLockedClocks(self._handle, target_clk, target_clk)
            except Exception:
                pass
        return self._clock_level

    def _query_nvidia_smi(self) -> tuple[float, int, float, float]:
        cmd = [
            "nvidia-smi",
            f"--id={self._device_index}",
            "--query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=2.0).strip()
        parts = [p.strip() for p in out.split(",")]
        power_w = float(parts[0])
        clock_mhz = int(float(parts[1]))
        temp_c = float(parts[2])
        util_pct = float(parts[3])
        return power_w, clock_mhz, temp_c, util_pct

    def sample_telemetry(self) -> TelemetrySample:
        now = time.perf_counter() - self._start_time
        if self._pynvml is not None and self._handle is not None:
            power_w = self._pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            clock_mhz = int(
                self._pynvml.nvmlDeviceGetClockInfo(self._handle, self._pynvml.NVML_CLOCK_SM)
            )
            temp_c = float(
                self._pynvml.nvmlDeviceGetTemperature(
                    self._handle, self._pynvml.NVML_TEMPERATURE_GPU
                )
            )
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            util_pct = float(util.gpu)
        else:
            power_w, clock_mhz, temp_c, util_pct = self._query_nvidia_smi()

        throttled = temp_c >= self._profile.thermal_throttle_temp_c
        return TelemetrySample(
            timestamp_s=now,
            power_w=power_w,
            clock_mhz=clock_mhz,
            temperature_c=temp_c,
            utilization_pct=util_pct,
            thermal_throttled=throttled,
            processor_target=self._target,
        )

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
        return self.sample_telemetry()

    def reset(self) -> None:
        self._start_time = time.perf_counter()
        self._clock_level = 1.0
        self._target = ProcessorTarget.GPU
