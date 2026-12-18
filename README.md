# Urja-Edge

**Energy-Adaptive Real-Time Object Detection** for edge and laptop AI accelerators (NVIDIA RTX 5050 Laptop GPU, Jetson Orin Nano, Raspberry Pi 5 + NPU).

Urja-Edge dynamically allocates processors (`CPU` / `GPU` / `NPU`) and scales DVFS clocks, model variants (`nano` / `small` / `medium`), input resolution (`320` / `480` / `640`), precision (`FP32` / `FP16` / `INT8`), Kalman-interpolated frame skipping, and early-exit depth to minimize **energy per frame (mJ)** and **energy-delay product (EDP)** while meeting a configurable **p95 latency deadline** (default `33 ms`) and **AP@50 accuracy floor**.

## Architecture

```mermaid
flowchart LR
    F["Video Frame"] --> CE["Context Estimator (Frame Diff + Prev Detections)"]
    CE --> CTRL["Adaptive Controller (T0 / T1 / T2 + Safety Governor)"]
    HAL["HAL Telemetry (Simulated / NVML)"] --> AD["Power Anomaly Detector"]
    AD --> CTRL
    CTRL -->|"processor, clock, model, res, prec, skip, exit"| DET["Detector / Kalman Interpolator"]
    DET --> HAL
    DET --> MET["Metrics & Pareto Plots"]
```

## Quickstart (One-Command Demo)

Runs end-to-end with the deterministic simulated backend (no external datasets or root privileges required):

```bash
pip install -e ".[dev]"
python scripts/run_demo.py
```

Outputs are written to `results/`:
- `results/results_report.md`
- `results/metrics.json`
- `results/pareto_frontiers.png`

## Controllers & Baselines

- **T0 (`t0_rule_hysteresis`)**: Rule-based governor with hysteresis across complexity & latency tiers.
- **T1 (`t1_linucb_bandit`)**: Disjoint LinUCB contextual bandit over the Pareto action catalog.
- **T2 (`t2_rl_safety`)**: Lightweight PyTorch DQN policy guarded by a deterministic T0 safety governor that falls back on deadline-miss rate or AP-drift violations.
- **Baselines**: `always_max_quality`, `static_low_power`, `os_default_governor`, `frame_skip_only` (Kalman uncertainty trigger), `dvfs_only`, `early_exit_only`.

## Security

- **Signed Configurations**: `src/urja_edge/security/config_signing.py` verifies HMAC-SHA256 config signatures on load using an environment-provided key (`URJA_CONFIG_SIGNING_KEY`).
- **Power Telemetry Anomaly Detection**: `src/urja_edge/security/anomaly_detector.py` flags out-of-bounds readings, sudden power spikes, and statistical outliers.

## Tests

```bash
pytest
```
