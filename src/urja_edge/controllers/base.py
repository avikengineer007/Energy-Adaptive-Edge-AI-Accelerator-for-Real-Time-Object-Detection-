"""Base controller interface, shared state, and discrete action catalog."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from urja_edge.hal import ProcessorTarget
from urja_edge.pipeline import ContextFeatures, DetectorAction


@dataclass(frozen=True)
class ControllerState:
    """State observed by every controller at each frame/window."""

    frame_idx: int
    context: ContextFeatures
    last_latency_ms: float
    last_energy_mj: float
    deadline_ms: float
    temperature_c: float
    thermal_throttled: bool
    supported_processors: tuple[ProcessorTarget, ...]
    ap_drift_estimate: float = 0.0

    def to_feature_vector(self) -> np.ndarray:
        """9D normalized state vector for contextual bandit and RL controllers."""
        ctx = self.context.to_vector()
        lat_ratio = float(np.clip(self.last_latency_ms / max(self.deadline_ms, 1.0), 0.0, 2.0)) / 2.0
        temp_norm = float(np.clip((self.temperature_c - 30.0) / 60.0, 0.0, 1.0))
        return np.concatenate([ctx, np.array([lat_ratio, temp_norm], dtype=np.float32)])


class BaseController(ABC):
    """Unified interface for T0, T1, T2, and all baseline controllers."""

    name: str = "base"

    @abstractmethod
    def select_action(self, state: ControllerState) -> DetectorAction:
        """Choose detector and hardware knobs for the next frame."""

    def observe(
        self,
        state: ControllerState,
        action: DetectorAction,
        latency_ms: float,
        energy_mj: float,
        missed_deadline: bool,
        quality_score: float,
    ) -> None:
        """Optional online learning hook called after frame execution."""

    def reset(self) -> None:
        """Reset internal controller state."""


def preferred_accelerator(supported: Sequence[ProcessorTarget]) -> ProcessorTarget:
    """Pick the highest-throughput accelerator available on the device."""
    if ProcessorTarget.GPU in supported:
        return ProcessorTarget.GPU
    if ProcessorTarget.NPU in supported:
        return ProcessorTarget.NPU
    return ProcessorTarget.CPU


def build_action_catalog(supported: Sequence[ProcessorTarget]) -> list[DetectorAction]:
    """Build a compact, diverse catalog of Pareto-relevant knob combinations."""
    accel = preferred_accelerator(supported)
    catalog: list[DetectorAction] = [
        # Ultra-low power / empty or static scenes
        DetectorAction(accel, 0.4, "nano", 320, "int8", skip_frames=2, early_exit_depth=0.5),
        DetectorAction(accel, 0.5, "nano", 320, "int8", skip_frames=1, early_exit_depth=0.75),
        DetectorAction(accel, 0.6, "nano", 480, "int8", skip_frames=1, early_exit_depth=0.75),
        # Balanced sparse-scene modes
        DetectorAction(accel, 0.6, "nano", 480, "fp16", skip_frames=0, early_exit_depth=1.0),
        DetectorAction(accel, 0.6, "small", 480, "int8", skip_frames=1, early_exit_depth=0.75),
        DetectorAction(accel, 0.75, "small", 480, "fp16", skip_frames=0, early_exit_depth=0.75),
        DetectorAction(accel, 0.8, "small", 480, "fp16", skip_frames=0, early_exit_depth=1.0),
        # High-accuracy crowded-scene modes
        DetectorAction(accel, 0.8, "small", 640, "fp16", skip_frames=0, early_exit_depth=1.0),
        DetectorAction(accel, 0.85, "medium", 480, "fp16", skip_frames=0, early_exit_depth=0.75),
        DetectorAction(accel, 1.0, "medium", 640, "fp16", skip_frames=0, early_exit_depth=1.0),
    ]
    if ProcessorTarget.CPU in supported and accel != ProcessorTarget.CPU:
        # CPU offload option for ultra-low complexity frames when GPU/NPU is idle-heavy
        catalog.append(
            DetectorAction(
                ProcessorTarget.CPU, 0.6, "nano", 320, "int8", skip_frames=2, early_exit_depth=0.5
            )
        )
    return catalog
