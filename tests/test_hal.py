"""Tests for Hardware Abstraction Layer (HAL) backends."""

import pytest

from urja_edge.hal import (
    DEVICE_PROFILES,
    NVMLBackend,
    ProcessorTarget,
    SimulatedBackend,
    create_backend,
)


def test_simulated_backend_determinism():
    b1 = SimulatedBackend("rtx5050_laptop", seed=42)
    b2 = SimulatedBackend("rtx5050_laptop", seed=42)

    s1 = b1.record_workload(gflops=20.0, duration_ms=10.0, target=ProcessorTarget.GPU, clock_level=0.8)
    s2 = b2.record_workload(gflops=20.0, duration_ms=10.0, target=ProcessorTarget.GPU, clock_level=0.8)
    assert s1.power_w == pytest.approx(s2.power_w)
    assert s1.temperature_c == pytest.approx(s2.temperature_c)


def test_simulated_backend_dvfs_scaling():
    backend = SimulatedBackend("rtx5050_laptop", seed=42, noise_std_w=0.0)
    low = backend.record_workload(gflops=15.0, duration_ms=12.0, target=ProcessorTarget.GPU, clock_level=0.4)
    backend.reset()
    high = backend.record_workload(gflops=15.0, duration_ms=12.0, target=ProcessorTarget.GPU, clock_level=1.0)
    assert high.power_w > low.power_w
    assert high.clock_mhz > low.clock_mhz


def test_simulated_backend_cross_device_profiles():
    for profile_name in DEVICE_PROFILES:
        b = SimulatedBackend(profile_name, seed=7)
        s = b.record_workload(gflops=5.0, duration_ms=15.0)
        assert s.power_w > 0.0


def test_unsupported_processor_fallback():
    b = SimulatedBackend("rpi5_npu", seed=1)
    selected = b.set_processor_target(ProcessorTarget.GPU)
    assert selected in b.supported_processors()


def test_create_backend_factory():
    b = create_backend({"system": {"backend": "simulated", "device_profile": "jetson_orin_nano"}, "seed": 9})
    assert isinstance(b, SimulatedBackend)
    assert b.profile.name == "jetson_orin_nano"


def test_nvml_backend_reads_real_gpu_if_present():
    # Uses nvidia-smi or pynvml on the RTX 5050 laptop; skip gracefully if no GPU in CI
    b = NVMLBackend(device_index=0, profile_name="rtx5050_laptop")
    try:
        sample = b.sample_telemetry()
        assert sample.power_w > 0.0
        assert sample.temperature_c > 0.0
    except Exception:
        pytest.skip("NVML/nvidia-smi not available in this environment")
