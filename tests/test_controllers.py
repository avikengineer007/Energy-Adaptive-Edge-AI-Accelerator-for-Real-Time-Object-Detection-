"""Tests for T0, T1, T2+Safety, and all 6 baseline controllers."""

from urja_edge.controllers import (
    ALL_CONTROLLERS,
    ControllerState,
    T0RuleGovernor,
    T1ContextualBandit,
    T2RLSafetyController,
    create_controller,
)
from urja_edge.hal import ProcessorTarget
from urja_edge.pipeline import ContextFeatures


def _make_state(
    frame_idx: int = 0,
    complexity: float = 0.5,
    last_latency_ms: float = 15.0,
    deadline_ms: float = 33.0,
    uncertainty: float = 0.1,
    throttled: bool = False,
    ap_drift: float = 0.0,
) -> ControllerState:
    ctx = ContextFeatures(
        frame_diff_norm=complexity,
        edge_density=complexity,
        prev_object_count=int(complexity * 12),
        prev_mean_box_area=0.05,
        prev_mean_confidence=0.85,
        tracker_uncertainty=uncertainty,
        forecast_complexity=complexity,
    )
    return ControllerState(
        frame_idx=frame_idx,
        context=ctx,
        last_latency_ms=last_latency_ms,
        last_energy_mj=300.0,
        deadline_ms=deadline_ms,
        temperature_c=55.0,
        thermal_throttled=throttled,
        supported_processors=(ProcessorTarget.CPU, ProcessorTarget.GPU),
        ap_drift_estimate=ap_drift,
    )


def test_all_controllers_implement_unified_interface():
    state = _make_state()
    for name in ALL_CONTROLLERS:
        ctrl = create_controller(name, {"seed": 42})
        action = ctrl.select_action(state)
        ctrl.observe(state, action, latency_ms=14.0, energy_mj=250.0, missed_deadline=False, quality_score=0.9)
        ctrl.reset()


def test_t0_hysteresis_requires_consecutive_frames():
    t0 = T0RuleGovernor(hysteresis_frames=3)
    # Initial tier is 1 (small/480). Send 1 high-complexity frame -> should stay tier 1
    a1 = t0.select_action(_make_state(complexity=0.9, last_latency_ms=10.0))
    assert a1.model_variant == "small"
    # Second high-complexity frame -> still tier 1
    a2 = t0.select_action(_make_state(complexity=0.9, last_latency_ms=10.0))
    assert a2.model_variant == "small"
    # Third consecutive high-complexity frame -> transitions to tier 2 (medium/640)
    a3 = t0.select_action(_make_state(complexity=0.9, last_latency_ms=10.0))
    assert a3.model_variant == "medium"


def test_t1_bandit_updates_without_error():
    t1 = T1ContextualBandit(seed=42)
    s = _make_state(complexity=0.2)
    for _ in range(25):
        a = t1.select_action(s)
        t1.observe(s, a, latency_ms=8.0, energy_mj=120.0, missed_deadline=False, quality_score=0.88)


def test_t2_safety_governor_falls_back_on_deadline_misses():
    t2 = T2RLSafetyController(
        safety_fallback=True,
        deadline_miss_window=6,
        max_window_miss_rate=0.20,
        seed=42,
    )
    s = _make_state(last_latency_ms=40.0)
    for i in range(6):
        a = t2.select_action(s)
        t2.observe(s, a, latency_ms=40.0, energy_mj=800.0, missed_deadline=True, quality_score=0.8)
    # Next call should trigger fallback to T0
    _ = t2.select_action(s)
    assert t2.fallback_events >= 1


def test_t2_safety_governor_falls_back_on_ap_drift():
    t2 = T2RLSafetyController(safety_fallback=True, ap_drift_tolerance=0.05, seed=42)
    s = _make_state(ap_drift=0.09)
    _ = t2.select_action(s)
    assert t2.fallback_events == 1
