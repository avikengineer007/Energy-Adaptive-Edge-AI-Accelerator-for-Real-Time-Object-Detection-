"""Detection accuracy (AP@50, mAP) and system energy/latency metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from urja_edge.pipeline import Detection


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def compute_ap_at_iou(
    preds_per_frame: Sequence[Sequence[Detection]],
    gts_per_frame: Sequence[Sequence[Detection]],
    iou_threshold: float = 0.50,
) -> float:
    """Compute micro-averaged AP at a given IoU threshold across all classes/frames."""
    all_preds: list[tuple[int, Detection]] = []
    total_gts = 0
    matched_gts: dict[tuple[int, int], bool] = {}

    for f_idx, (preds, gts) in enumerate(zip(preds_per_frame, gts_per_frame)):
        total_gts += len(gts)
        for g_idx in range(len(gts)):
            matched_gts[(f_idx, g_idx)] = False
        for p in preds:
            all_preds.append((f_idx, p))

    if total_gts == 0:
        return 1.0 if not all_preds else 0.0
    if not all_preds:
        return 0.0

    all_preds.sort(key=lambda item: item[1].confidence, reverse=True)
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    for i, (f_idx, pred) in enumerate(all_preds):
        gts = gts_per_frame[f_idx]
        best_iou = iou_threshold
        best_g = -1
        for g_idx, gt in enumerate(gts):
            if gt.class_id != pred.class_id:
                continue
            if matched_gts[(f_idx, g_idx)]:
                continue
            iou = _box_iou(pred.bbox_xyxy, gt.bbox_xyxy)
            if iou >= best_iou:
                best_iou = iou
                best_g = g_idx
        if best_g >= 0:
            matched_gts[(f_idx, best_g)] = True
            tp[i] = 1.0
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / total_gts
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # 101-point COCO-style interpolation
    recall_levels = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in recall_levels:
        p_above = precisions[recalls >= r]
        ap += float(np.max(p_above)) if p_above.size > 0 else 0.0
    return ap / 101.0


def compute_map_50_95(
    preds_per_frame: Sequence[Sequence[Detection]],
    gts_per_frame: Sequence[Sequence[Detection]],
) -> float:
    """Compute mAP@[0.50:0.95] across 10 IoU thresholds."""
    thresholds = np.linspace(0.50, 0.95, 10)
    aps = [compute_ap_at_iou(preds_per_frame, gts_per_frame, float(t)) for t in thresholds]
    return float(np.mean(aps))


@dataclass(frozen=True)
class EpisodeMetrics:
    """Complete evaluation summary for one controller on a dataset."""

    controller: str
    frames: int
    energy_per_frame_mj: float
    avg_power_w: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    deadline_miss_rate: float
    ap50: float
    map_50_95: float
    energy_delay_product_mjs: float
    projected_battery_hours: float
    thermal_throttle_events: int
    power_anomalies: int
    safety_fallbacks: int

    def to_dict(self) -> dict:
        return asdict(self)
