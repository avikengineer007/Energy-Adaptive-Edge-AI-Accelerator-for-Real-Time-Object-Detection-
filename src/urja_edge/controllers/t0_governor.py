"""T0: Rule-based governor with hysteresis."""

from __future__ import annotations

from urja_edge.pipeline import DetectorAction
from .base import BaseController, ControllerState, preferred_accelerator


class T0RuleGovernor(BaseController):
    """Deterministic rule-based governor with hysteresis across complexity & latency tiers."""

    name = "t0_rule_hysteresis"

    def __init__(
        self,
        latency_high_ratio: float = 0.85,
        latency_low_ratio: float = 0.55,
        complexity_high: float = 0.65,
        complexity_low: float = 0.30,
        hysteresis_frames: int = 3,
    ) -> None:
        self._lat_high = latency_high_ratio
        self._lat_low = latency_low_ratio
        self._comp_high = complexity_high
        self._comp_low = complexity_low
        self._hysteresis = max(1, hysteresis_frames)
        self._tier = 1  # 0: low, 1: balanced, 2: high
        self._pending_tier: int | None = None
        self._pending_count: int = 0

    def _desired_tier(self, state: ControllerState) -> int:
        lat_ratio = state.last_latency_ms / max(state.deadline_ms, 1.0)
        comp = state.context.forecast_complexity

        # Emergency scale-down on high latency or thermal throttling
        if state.thermal_throttled or lat_ratio > self._lat_high:
            return 0
        if comp >= self._comp_high and lat_ratio < self._lat_high:
            return 2
        if comp <= self._comp_low and lat_ratio < self._lat_low:
            return 0
        return 1

    def select_action(self, state: ControllerState) -> DetectorAction:
        target_tier = self._desired_tier(state)
        if target_tier != self._tier:
            if self._pending_tier == target_tier:
                self._pending_count += 1
            else:
                self._pending_tier = target_tier
                self._pending_count = 1
            if self._pending_count >= self._hysteresis:
                self._tier = target_tier
                self._pending_tier = None
                self._pending_count = 0
        else:
            self._pending_tier = None
            self._pending_count = 0

        accel = preferred_accelerator(state.supported_processors)
        if self._tier == 0:
            skip = 2 if state.context.tracker_uncertainty < 0.35 else 1
            return DetectorAction(
                processor_target=accel,
                clock_level=0.5,
                model_variant="nano",
                input_resolution=320,
                precision="int8",
                skip_frames=skip,
                early_exit_depth=0.5 if comp_low(state) else 0.75,
            )
        if self._tier == 2:
            return DetectorAction(
                processor_target=accel,
                clock_level=1.0,
                model_variant="medium",
                input_resolution=640,
                precision="fp16",
                skip_frames=0,
                early_exit_depth=1.0,
            )
        return DetectorAction(
            processor_target=accel,
            clock_level=0.75,
            model_variant="small",
            input_resolution=480,
            precision="fp16",
            skip_frames=0,
            early_exit_depth=0.75 if state.context.forecast_complexity < 0.5 else 1.0,
        )

    def reset(self) -> None:
        self._tier = 1
        self._pending_tier = None
        self._pending_count = 0


def comp_low(state: ControllerState) -> bool:
    return state.context.forecast_complexity < 0.25
