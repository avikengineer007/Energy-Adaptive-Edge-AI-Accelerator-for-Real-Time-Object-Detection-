"""Lightweight Kalman box tracker for frame-skip interpolation and uncertainty estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Normalized [0, 1] bounding-box detection."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int


class _SingleBoxKalman:
    """Constant-velocity 8-state Kalman filter: [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, det: Detection) -> None:
        x1, y1, x2, y2 = det.bbox_xyxy
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        w, h = max(1e-3, x2 - x1), max(1e-3, y2 - y1)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64) * 0.02
        self.P[4:, 4:] *= 2.0
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0
        self.Q = np.eye(8, dtype=np.float64) * 1e-4
        self.Q[4:, 4:] *= 5.0
        self.R = np.eye(4, dtype=np.float64) * 1e-3
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.steps_since_update = 0

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.steps_since_update += 1

    def update(self, det: Detection) -> None:
        x1, y1, x2, y2 = det.bbox_xyxy
        z = np.array(
            [(x1 + x2) * 0.5, (y1 + y2) * 0.5, max(1e-3, x2 - x1), max(1e-3, y2 - y1)],
            dtype=np.float64,
        )
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.steps_since_update = 0

    def to_detection(self) -> Detection:
        cx, cy, w, h = self.x[:4]
        w = max(1e-3, float(w))
        h = max(1e-3, float(h))
        x1 = float(np.clip(cx - w * 0.5, 0.0, 1.0))
        y1 = float(np.clip(cy - h * 0.5, 0.0, 1.0))
        x2 = float(np.clip(cx + w * 0.5, 0.0, 1.0))
        y2 = float(np.clip(cy + h * 0.5, 0.0, 1.0))
        decay = 0.96 ** self.steps_since_update
        return Detection(
            bbox_xyxy=(x1, y1, x2, y2),
            confidence=float(self.confidence * decay),
            class_id=self.class_id,
        )

    @property
    def uncertainty(self) -> float:
        return float(np.trace(self.P[:4, :4]))


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


class KalmanBoxTracker:
    """Multi-object Kalman tracker for skipped-frame interpolation and uncertainty reporting."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 5) -> None:
        self._tracks: list[_SingleBoxKalman] = []
        self._iou_threshold = iou_threshold
        self._max_age = max_age

    def predict_only(self) -> list[Detection]:
        """Advance all tracks by one frame without a detector measurement."""
        for trk in self._tracks:
            trk.predict()
        self._tracks = [t for t in self._tracks if t.steps_since_update <= self._max_age]
        return [t.to_detection() for t in self._tracks]

    def update(self, detections: Sequence[Detection]) -> list[Detection]:
        """Predict and associate new detections via greedy IoU matching."""
        for trk in self._tracks:
            trk.predict()

        unmatched_dets = list(range(len(detections)))
        for trk in self._tracks:
            pred_box = trk.to_detection().bbox_xyxy
            best_idx = -1
            best_iou = self._iou_threshold
            for idx in unmatched_dets:
                score = _iou(pred_box, detections[idx].bbox_xyxy)
                if score > best_iou and detections[idx].class_id == trk.class_id:
                    best_iou = score
                    best_idx = idx
            if best_idx >= 0:
                trk.update(detections[best_idx])
                unmatched_dets.remove(best_idx)

        for idx in unmatched_dets:
            self._tracks.append(_SingleBoxKalman(detections[idx]))

        self._tracks = [t for t in self._tracks if t.steps_since_update <= self._max_age]
        return [t.to_detection() for t in self._tracks]

    @property
    def uncertainty(self) -> float:
        """Normalized mean positional uncertainty across active tracks in [0, 1]."""
        if not self._tracks:
            return 0.0
        mean_trace = float(np.mean([t.uncertainty for t in self._tracks]))
        return float(np.clip(mean_trace / 0.15, 0.0, 1.0))

    def reset(self) -> None:
        self._tracks.clear()
