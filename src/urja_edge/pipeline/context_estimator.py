"""Cheap context estimator for next-frame scene complexity forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class ContextFeatures:
    """Compact feature vector describing current and forecasted frame complexity."""

    frame_diff_norm: float
    edge_density: float
    prev_object_count: int
    prev_mean_box_area: float
    prev_mean_confidence: float
    tracker_uncertainty: float
    forecast_complexity: float

    def to_vector(self) -> np.ndarray:
        """Return normalized 7D feature vector for bandit/RL controllers."""
        return np.array(
            [
                self.frame_diff_norm,
                self.edge_density,
                min(self.prev_object_count / 20.0, 1.0),
                self.prev_mean_box_area,
                self.prev_mean_confidence,
                self.tracker_uncertainty,
                self.forecast_complexity,
            ],
            dtype=np.float32,
        )


class ContextEstimator:
    """Estimates scene complexity using downsampled frame differences and detection stats."""

    def __init__(self, downsample_size: tuple[int, int] = (64, 48), ema_alpha: float = 0.4) -> None:
        self._downsample_size = downsample_size
        self._ema_alpha = ema_alpha
        self._prev_small_gray: np.ndarray | None = None
        self._ema_complexity: float = 0.5

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, self._downsample_size, interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small.astype(np.float32) / 255.0

    def estimate(
        self,
        frame: np.ndarray,
        prev_boxes_norm: Sequence[tuple[float, float, float, float]] = (),
        prev_confidences: Sequence[float] = (),
        tracker_uncertainty: float = 0.0,
    ) -> ContextFeatures:
        """Compute frame-diff, edge density, and forecasted complexity in < 0.3 ms."""
        gray = self._preprocess(frame)
        if self._prev_small_gray is None:
            frame_diff = 0.0
        else:
            frame_diff = float(np.mean(np.abs(gray - self._prev_small_gray)))
        self._prev_small_gray = gray

        # Cheap gradient-magnitude proxy for texture/clutter
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))
        edge_density = float(np.clip((np.mean(gx) + np.mean(gy)) * 4.0, 0.0, 1.0))

        obj_count = len(prev_boxes_norm)
        if obj_count > 0:
            areas = [max(0.0, (x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in prev_boxes_norm]
            mean_area = float(np.clip(np.mean(areas), 0.0, 1.0))
            mean_conf = float(np.clip(np.mean(prev_confidences) if prev_confidences else 0.7, 0.0, 1.0))
        else:
            mean_area = 0.0
            mean_conf = 0.0

        # Weighted complexity score in [0, 1]
        count_score = min(obj_count / 15.0, 1.0)
        motion_score = float(np.clip(frame_diff * 5.0, 0.0, 1.0))
        raw_complexity = float(
            np.clip(
                0.35 * count_score
                + 0.25 * motion_score
                + 0.20 * edge_density
                + 0.20 * float(np.clip(tracker_uncertainty, 0.0, 1.0)),
                0.0,
                1.0,
            )
        )
        self._ema_complexity = (
            self._ema_alpha * raw_complexity + (1.0 - self._ema_alpha) * self._ema_complexity
        )

        return ContextFeatures(
            frame_diff_norm=motion_score,
            edge_density=edge_density,
            prev_object_count=obj_count,
            prev_mean_box_area=mean_area,
            prev_mean_confidence=mean_conf,
            tracker_uncertainty=float(np.clip(tracker_uncertainty, 0.0, 1.0)),
            forecast_complexity=float(np.clip(self._ema_complexity, 0.0, 1.0)),
        )

    def reset(self) -> None:
        self._prev_small_gray = None
        self._ema_complexity = 0.5
