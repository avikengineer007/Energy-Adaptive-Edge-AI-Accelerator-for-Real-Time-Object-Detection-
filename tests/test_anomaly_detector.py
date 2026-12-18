"""Tests for power telemetry anomaly detector."""

from urja_edge.security import PowerAnomalyDetector


def test_normal_stream_passes():
    det = PowerAnomalyDetector(window_size=10, z_threshold=3.5)
    for p in [20.0, 20.5, 19.8, 20.2, 20.1, 20.4, 19.9]:
        rep = det.update(p)
        assert not rep.is_anomaly


def test_out_of_bounds_flagged():
    det = PowerAnomalyDetector(min_power_w=1.0, max_power_w=150.0)
    assert det.update(0.1).reason == "out_of_physical_bounds"
    assert det.update(250.0).reason == "out_of_physical_bounds"


def test_step_spike_flagged():
    det = PowerAnomalyDetector(max_delta_w_per_step=30.0)
    assert not det.update(20.0).is_anomaly
    rep = det.update(75.0)
    assert rep.is_anomaly
    assert rep.reason == "step_spike"


def test_statistical_outlier_flagged():
    det = PowerAnomalyDetector(window_size=10, z_threshold=3.0, max_delta_w_per_step=100.0)
    for _ in range(8):
        assert not det.update(25.0).is_anomaly
    rep = det.update(40.0)
    assert rep.is_anomaly
    assert rep.reason == "statistical_outlier"
