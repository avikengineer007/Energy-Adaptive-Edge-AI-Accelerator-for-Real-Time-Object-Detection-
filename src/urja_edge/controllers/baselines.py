"""Baseline controllers for comparison against T0, T1, and T2."""

from __future__ import annotations

from urja_edge.pipeline import DetectorAction
from .base import BaseController, ControllerState, preferred_accelerator


class AlwaysMaxQualityBaseline(BaseController):
    name = "always_max_quality"

    def select_action(self, state: ControllerState) -> DetectorAction:
        return DetectorAction(
            processor_target=preferred_accelerator(state.supported_processors),
            clock_level=1.0,
            model_variant="medium",
            input_resolution=640,
            precision="fp32",
            skip_frames=0,
            early_exit_depth=1.0,
        )


class StaticLowPowerBaseline(BaseController):
    name = "static_low_power"

    def select_action(self, state: ControllerState) -> DetectorAction:
        return DetectorAction(
            processor_target=state.supported_processors[0],
            clock_level=0.4,
            model_variant="nano",
            input_resolution=320,
            precision="int8",
            skip_frames=1,
            early_exit_depth=0.5,
        )


class OSDefaultGovernorBaseline(BaseController):
    name = "os_default_governor"

    def select_action(self, state: ControllerState) -> DetectorAction:
        return DetectorAction(
            processor_target=preferred_accelerator(state.supported_processors),
            clock_level=0.8,
            model_variant="small",
            input_resolution=480,
            precision="fp16",
            skip_frames=0,
            early_exit_depth=1.0,
        )


class FrameSkipOnlyBaseline(BaseController):
    """Fixed detector config; triggers frame skips based on Kalman tracker uncertainty."""

    name = "frame_skip_only"

    def __init__(self, uncertainty_threshold: float = 0.35, max_skip: int = 2) -> None:
        self._thresh = uncertainty_threshold
        self._max_skip = max_skip

    def select_action(self, state: ControllerState) -> DetectorAction:
        skip = self._max_skip if state.context.tracker_uncertainty < self._thresh else 0
        return DetectorAction(
            processor_target=preferred_accelerator(state.supported_processors),
            clock_level=1.0,
            model_variant="medium",
            input_resolution=640,
            precision="fp16",
            skip_frames=skip,
            early_exit_depth=1.0,
        )


class DVFSOnlyBaseline(BaseController):
    """Fixed model/resolution; scales only DVFS clock level based on latency headroom."""

    name = "dvfs_only"

    def select_action(self, state: ControllerState) -> DetectorAction:
        lat_ratio = state.last_latency_ms / max(state.deadline_ms, 1.0)
        if lat_ratio > 0.85 or state.thermal_throttled:
            clk = 0.5
        elif lat_ratio < 0.5:
            clk = 0.65
        else:
            clk = 0.85
        return DetectorAction(
            processor_target=preferred_accelerator(state.supported_processors),
            clock_level=clk,
            model_variant="small",
            input_resolution=480,
            precision="fp16",
            skip_frames=0,
            early_exit_depth=1.0,
        )


class EarlyExitOnlyBaseline(BaseController):
    """Fixed DVFS/model/resolution; scales only early-exit depth by scene complexity."""

    name = "early_exit_only"

    def select_action(self, state: ControllerState) -> DetectorAction:
        comp = state.context.forecast_complexity
        if comp < 0.30:
            depth = 0.5
        elif comp < 0.65:
            depth = 0.75
        else:
            depth = 1.0
        return DetectorAction(
            processor_target=preferred_accelerator(state.supported_processors),
            clock_level=1.0,
            model_variant="medium",
            input_resolution=640,
            precision="fp16",
            skip_frames=0,
            early_exit_depth=depth,
        )
