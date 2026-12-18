"""Tests for context estimator, Kalman tracker, and simulated detector."""

import numpy as np

from urja_edge.hal import DEVICE_PROFILES, ProcessorTarget
from urja_edge.pipeline import (
    ContextEstimator,
    Detection,
    DetectorAction,
    KalmanBoxTracker,
    SimulatedDetector,
)


def test_context_estimator_detects_motion_increase():
    est = ContextEstimator()
    f0 = np.zeros((120, 160, 3), dtype=np.uint8)
    c0 = est.estimate(f0, prev_boxes_norm=[], tracker_uncertainty=0.0)

    f1 = f0.copy()
    f1[20:100, 30:130] = 255
    c1 = est.estimate(
        f1,
        prev_boxes_norm=[(0.1, 0.1, 0.4, 0.4), (0.5, 0.5, 0.8, 0.8)],
        prev_confidences=[0.9, 0.85],
        tracker_uncertainty=0.2,
    )
    assert c1.frame_diff_norm > c0.frame_diff_norm
    assert c1.forecast_complexity > c0.forecast_complexity
    assert c1.to_vector().shape == (7,)


def test_kalman_tracker_interpolates_skipped_frames():
    tracker = KalmanBoxTracker()
    d1 = Detection((0.10, 0.20, 0.20, 0.30), 0.9, 0)
    d2 = Detection((0.12, 0.20, 0.22, 0.30), 0.9, 0)
    tracker.update([d1])
    tracker.update([d2])

    u_before = tracker.uncertainty
    interp = tracker.predict_only()
    assert len(interp) == 1
    # Should have moved rightwards due to positive vx
    assert interp[0].bbox_xyxy[0] > d2.bbox_xyxy[0]
    assert tracker.uncertainty > u_before


def test_simulated_detector_knobs_affect_latency_and_gflops():
    det = SimulatedDetector(seed=42)
    profile = DEVICE_PROFILES["rtx5050_laptop"]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    gt = [Detection((0.1, 0.1, 0.3, 0.3), 1.0, 0)]

    fast = det.infer(
        frame,
        DetectorAction(
            processor_target=ProcessorTarget.GPU,
            clock_level=1.0,
            model_variant="nano",
            input_resolution=320,
            precision="int8",
            early_exit_depth=0.5,
        ),
        profile,
        gt,
    )
    heavy = det.infer(
        frame,
        DetectorAction(
            processor_target=ProcessorTarget.GPU,
            clock_level=0.6,
            model_variant="medium",
            input_resolution=640,
            precision="fp32",
            early_exit_depth=1.0,
        ),
        profile,
        gt,
    )
    assert fast.gflops < heavy.gflops
    assert fast.latency_ms < heavy.latency_ms
