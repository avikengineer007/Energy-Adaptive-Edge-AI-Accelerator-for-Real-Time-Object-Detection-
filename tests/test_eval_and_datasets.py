"""Tests for datasets, evaluation metrics, closed-loop runner, and Pareto plotting."""

import json
from pathlib import Path

import cv2
import numpy as np

from urja_edge.controllers import create_controller
from urja_edge.datasets import COCOVideoClipDataset, SyntheticSceneDataset
from urja_edge.eval import compute_ap_at_iou, evaluate_controller, plot_pareto_frontiers
from urja_edge.hal import SimulatedBackend
from urja_edge.pipeline import Detection, SimulatedDetector


def test_synthetic_dataset_scenarios_and_determinism():
    ds1 = list(SyntheticSceneDataset(num_frames=30, scenarios=("empty", "sparse", "crowded"), seed=42))
    ds2 = list(SyntheticSceneDataset(num_frames=30, scenarios=("empty", "sparse", "crowded"), seed=42))
    assert len(ds1) == 30
    assert len(ds1[0].ground_truth) == 0
    assert len(ds1[15].ground_truth) == 3
    assert len(ds1[25].ground_truth) == 11
    assert np.array_equal(ds1[15].image, ds2[15].image)


def test_coco_clip_dataset_loader(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "f0.png"), img)
    ann = {
        "images": [{"id": 1, "file_name": "f0.png"}],
        "annotations": [{"image_id": 1, "bbox": [20, 10, 40, 20], "category_id": 2}],
    }
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    ds = list(COCOVideoClipDataset(img_dir, ann_path))
    assert len(ds) == 1
    assert len(ds[0].ground_truth) == 1
    assert ds[0].ground_truth[0].class_id == 2


def test_ap50_exact_match():
    gt = [[Detection((0.1, 0.1, 0.3, 0.3), 1.0, 0)]]
    pred = [[Detection((0.1, 0.1, 0.3, 0.3), 0.95, 0)]]
    assert compute_ap_at_iou(pred, gt, iou_threshold=0.5) == 1.0


def test_end_to_end_evaluation_and_pareto_plot(tmp_path: Path):
    cfg = {
        "seed": 42,
        "sla": {"latency_deadline_ms": 33.0, "battery_budget_wh": 50.0},
        "security": {"anomaly_detector": {"window_size": 20, "z_threshold": 4.0}},
    }
    dataset = list(SyntheticSceneDataset(num_frames=60, seed=42))
    hal = SimulatedBackend("rtx5050_laptop", seed=42)
    det = SimulatedDetector(seed=42)

    results = []
    for name in ("t0", "t2", "always_max"):
        ctrl = create_controller(name, cfg)
        m = evaluate_controller(ctrl, dataset, hal, det, cfg)
        results.append(m)
        assert m.frames == 60
        assert m.energy_per_frame_mj > 0.0
        assert 0.0 <= m.ap50 <= 1.0

    plot_file = plot_pareto_frontiers(results, tmp_path / "pareto.png", deadline_ms=33.0)
    assert plot_file.exists() and plot_file.stat().st_size > 1000
