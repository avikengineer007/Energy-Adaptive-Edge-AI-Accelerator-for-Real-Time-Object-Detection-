"""Power telemetry anomaly detector for security and sensor-integrity checks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AnomalyReport:
    """Result of evaluating a single power telemetry reading."""

    is_anomaly: bool
    reason: str
    z_score: float
    power_w: float


class PowerAnomalyDetector:
    """Detects physically implausible, sudden-spike, or statistical-outlier power readings."""

    def __init__(
        self,
        window_size: int = 20,
        z_threshold: float = 3.5,
        min_power_w: float = 0.5,
        max_power_w: float = 175.0,
        max_delta_w_per_step: float = 90.0,
    ) -> None:
        self._window: deque[float] = deque(maxlen=window_size)
        self._z_threshold = z_threshold
        self._min_power_w = min_power_w
        self._max_power_w = max_power_w
        self._max_delta_w = max_delta_w_per_step
        self._prev_power: float | None = None

    def update(self, power_w: float) -> AnomalyReport:
        """Check a new power reading against physical bounds, step delta, and rolling z-score."""
        if not math.isfinite(power_w) or power_w < self._min_power_w or power_w > self._max_power_w:
            return AnomalyReport(
                is_anomaly=True,
                reason="out_of_physical_bounds",
                z_score=float("inf"),
                power_w=power_w,
            )

        if self._prev_power is not None and abs(power_w - self._prev_power) > self._max_delta_w:
            self._prev_power = power_w
            return AnomalyReport(
                is_anomaly=True,
                reason="step_spike",
                z_score=float("inf"),
                power_w=power_w,
            )

        z_score = 0.0
        if len(self._window) >= 5:
            mean = sum(self._window) / len(self._window)
            var = sum((x - mean) ** 2 for x in self._window) / len(self._window)
            std = max(math.sqrt(var), 0.25)
            z_score = abs(power_w - mean) / std
            if z_score > self._z_threshold:
                self._prev_power = power_w
                return AnomalyReport(
                    is_anomaly=True,
                    reason="statistical_outlier",
                    z_score=z_score,
                    power_w=power_w,
                )

        self._window.append(power_w)
        self._prev_power = power_w
        return AnomalyReport(is_anomaly=False, reason="ok", z_score=z_score, power_w=power_w)

    def reset(self) -> None:
        self._window.clear()
        self._prev_power = None
