"""Closed-loop evaluation runner for Urja-Edge controllers and baselines."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from urja_edge.controllers import BaseController, ControllerState
from urja_edge.datasets import FrameItem
from urja_edge.hal import HardwareBackend
from urja_edge.pipeline import (
    ContextEstimator,
    Detection,
    DetectorBackend,
    KalmanBoxTracker,
)
from urja_edge.security import PowerAnomalyDetector
from .metrics import EpisodeMetrics, compute_ap_at_iou, compute_map_50_95


def evaluate_controller(
    controller: BaseController,
    dataset: Iterable[FrameItem],
    hal: HardwareBackend,
    detector: DetectorBackend,
    config: dict[str, Any],
) -> EpisodeMetrics:
    """Run closed-loop adaptive detection across all frames and compute full metrics."""
    sla_cfg = config.get("sla", {})
    sec_cfg = config.get("security", {}).get("anomaly_detector", {})
    deadline_ms = float(sla_cfg.get("latency_deadline_ms", 33.0))
    battery_wh = float(sla_cfg.get("battery_budget_wh", 50.0))

    controller.reset()
    hal.reset()
    if hasattr(detector, "reset"):
        detector.reset(int(config.get("seed", 42)))

    ctx_est = ContextEstimator()
    tracker = KalmanBoxTracker()
    anomaly_det = PowerAnomalyDetector(**sec_cfg)

    latencies_ms: list[float] = []
    energies_mj: list[float] = []
    powers_w: list[float] = []
    preds_all: list[list[Detection]] = []
    gts_all: list[list[Detection]] = []

    throttle_events = 0
    anomaly_count = 0
    skip_budget = 0
    prev_dets: list[Detection] = []
    last_lat_ms = 12.0
    last_energy_mj = 250.0
    running_quality = 0.92

    for item in dataset:
        ctx = ctx_est.estimate(
            item.image,
            prev_boxes_norm=[d.bbox_xyxy for d in prev_dets],
            prev_confidences=[d.confidence for d in prev_dets],
            tracker_uncertainty=tracker.uncertainty,
        )
        telemetry = hal.sample_telemetry()
        state = ControllerState(
            frame_idx=item.frame_idx,
            context=ctx,
            last_latency_ms=last_lat_ms,
            last_energy_mj=last_energy_mj,
            deadline_ms=deadline_ms,
            temperature_c=telemetry.temperature_c,
            thermal_throttled=telemetry.thermal_throttled,
            supported_processors=tuple(hal.supported_processors()),
            ap_drift_estimate=max(0.0, 0.93 - running_quality),
        )
        action = controller.select_action(state)

        if skip_budget > 0 and prev_dets:
            # Interpolate using Kalman tracker; negligible compute
            dets = tracker.predict_only()
            lat_ms = 0.8
            gflops = 0.02
            skip_budget -= 1
        else:
            res = detector.infer(item.image, action, hal.profile, item.ground_truth)
            dets = tracker.update(res.detections) if res.detections else tracker.predict_only()
            lat_ms = res.latency_ms
            gflops = res.gflops
            skip_budget = action.skip_frames

        sample = hal.record_workload(
            gflops=gflops,
            duration_ms=lat_ms,
            target=action.processor_target,
            clock_level=action.clock_level,
        )
        rep = anomaly_det.update(sample.power_w)
        if rep.is_anomaly:
            anomaly_count += 1
        if sample.thermal_throttled:
            throttle_events += 1

        energy_mj = sample.power_w * lat_ms  # W * ms == mJ
        missed = lat_ms > deadline_ms

        # Lightweight online quality proxy (recall vs GT when available)
        if item.ground_truth:
            q_proxy = min(1.0, len(dets) / max(len(item.ground_truth), 1))
        else:
            q_proxy = 1.0 if not dets else 0.85
        running_quality = 0.9 * running_quality + 0.1 * q_proxy

        controller.observe(
            state=state,
            action=action,
            latency_ms=lat_ms,
            energy_mj=energy_mj,
            missed_deadline=missed,
            quality_score=q_proxy,
        )

        latencies_ms.append(lat_ms)
        energies_mj.append(energy_mj)
        powers_w.append(sample.power_w)
        preds_all.append(dets)
        gts_all.append(item.ground_truth)
        prev_dets = dets
        last_lat_ms = lat_ms
        last_energy_mj = energy_mj

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    eng_arr = np.array(energies_mj, dtype=np.float64)
    pwr_arr = np.array(powers_w, dtype=np.float64)

    mean_e = float(np.mean(eng_arr))
    mean_p = float(np.mean(pwr_arr))
    mean_lat = float(np.mean(lat_arr))
    ap50 = compute_ap_at_iou(preds_all, gts_all, iou_threshold=0.50)
    map_all = compute_map_50_95(preds_all, gts_all)
    edp = (mean_e * mean_lat) / 1000.0  # mJ * s
    battery_hours = battery_wh / max(mean_p, 0.1)

    return EpisodeMetrics(
        controller=controller.name,
        frames=len(latencies_ms),
        energy_per_frame_mj=mean_e,
        avg_power_w=mean_p,
        p50_latency_ms=float(np.percentile(lat_arr, 50)),
        p95_latency_ms=float(np.percentile(lat_arr, 95)),
        p99_latency_ms=float(np.percentile(lat_arr, 99)),
        deadline_miss_rate=float(np.mean(lat_arr > deadline_ms)),
        ap50=ap50,
        map_50_95=map_all,
        energy_delay_product_mjs=edp,
        projected_battery_hours=battery_hours,
        thermal_throttle_events=throttle_events,
        power_anomalies=anomaly_count,
        safety_fallbacks=int(getattr(controller, "fallback_events", 0)),
    )
