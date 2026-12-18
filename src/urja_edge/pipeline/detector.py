"""Object detector abstraction, knob configuration, and simulated/YOLO backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from urja_edge.hal import DeviceProfile, ProcessorTarget
from .tracker import Detection


@dataclass(frozen=True)
class DetectorAction:
    """Complete set of per-frame / per-window control knobs."""

    processor_target: ProcessorTarget = ProcessorTarget.GPU
    clock_level: float = 1.0
    model_variant: str = "medium"   # nano | small | medium
    input_resolution: int = 640     # 320 | 480 | 640
    precision: str = "fp16"         # fp32 | fp16 | int8
    skip_frames: int = 0            # 0..3
    early_exit_depth: float = 1.0   # 0.5 | 0.75 | 1.0


@dataclass(frozen=True)
class InferenceResult:
    """Output of a single detector invocation."""

    detections: list[Detection]
    latency_ms: float
    gflops: float
    skipped: bool = False


class DetectorBackend(ABC):
    """Abstract detector supporting dynamic model, resolution, precision, and early-exit."""

    @abstractmethod
    def infer(
        self,
        frame: np.ndarray,
        action: DetectorAction,
        profile: DeviceProfile,
        ground_truth: Sequence[Detection] = (),
    ) -> InferenceResult:
        """Run detection (or skip) according to `action`."""


# Base GFLOPs at 640x640 FP32 full-depth
_VARIANT_GFLOPS = {"nano": 8.7, "small": 28.6, "medium": 78.9}
_VARIANT_BASE_RECALL = {"nano": 0.87, "small": 0.93, "medium": 0.97}
_PRECISION_COMPUTE_MULT = {"fp32": 1.0, "fp16": 0.55, "int8": 0.35}
_PRECISION_ACC_PENALTY = {"fp32": 0.0, "fp16": 0.005, "int8": 0.022}


class SimulatedDetector(DetectorBackend):
    """Deterministic analytical latency/GFLOPs/accuracy model for offline evaluation."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def infer(
        self,
        frame: np.ndarray,
        action: DetectorAction,
        profile: DeviceProfile,
        ground_truth: Sequence[Detection] = (),
    ) -> InferenceResult:
        res_scale = (action.input_resolution / 640.0) ** 2
        base_gflops = _VARIANT_GFLOPS.get(action.model_variant, 28.6)
        prec_mult = _PRECISION_COMPUTE_MULT.get(action.precision, 0.55)
        exit_mult = float(np.clip(action.early_exit_depth, 0.3, 1.0))
        gflops = base_gflops * res_scale * prec_mult * exit_mult

        if action.processor_target == ProcessorTarget.GPU and profile.gpu_peak_gflops > 0:
            peak_gflops = profile.gpu_peak_gflops
            overhead_ms = 2.2
        elif action.processor_target == ProcessorTarget.NPU and profile.npu_peak_gflops > 0:
            peak_gflops = profile.npu_peak_gflops
            overhead_ms = 1.8
        else:
            peak_gflops = profile.cpu_peak_gflops
            overhead_ms = 3.5

        effective_gflops_per_s = max(peak_gflops * action.clock_level * 0.42, 1.0)
        compute_ms = (gflops / effective_gflops_per_s) * 1000.0
        jitter_ms = float(self._rng.normal(0.0, 0.25))
        latency_ms = max(1.0, overhead_ms + compute_ms + jitter_ms)

        # Model detection quality as a function of variant, resolution, precision, early-exit
        base_recall = _VARIANT_BASE_RECALL.get(action.model_variant, 0.90)
        res_penalty = max(0.0, (640 - action.input_resolution) / 640.0) * 0.06
        prec_penalty = _PRECISION_ACC_PENALTY.get(action.precision, 0.005)
        exit_penalty = max(0.0, 1.0 - exit_mult) * 0.07
        keep_prob = float(np.clip(base_recall - res_penalty - prec_penalty - exit_penalty, 0.45, 0.99))

        box_noise = 0.004 + (1.0 - keep_prob) * 0.035
        preds: list[Detection] = []
        for gt in ground_truth:
            if self._rng.random() <= keep_prob:
                x1, y1, x2, y2 = gt.bbox_xyxy
                dx1, dy1, dx2, dy2 = self._rng.normal(0.0, box_noise, size=4)
                nx1 = float(np.clip(x1 + dx1, 0.0, 0.98))
                ny1 = float(np.clip(y1 + dy1, 0.0, 0.98))
                nx2 = float(np.clip(max(nx1 + 0.01, x2 + dx2), 0.02, 1.0))
                ny2 = float(np.clip(max(ny1 + 0.01, y2 + dy2), 0.02, 1.0))
                conf = float(np.clip(keep_prob - abs(self._rng.normal(0.0, 0.05)), 0.1, 0.99))
                preds.append(Detection((nx1, ny1, nx2, ny2), conf, gt.class_id))

        return InferenceResult(detections=preds, latency_ms=latency_ms, gflops=gflops, skipped=False)

    def reset(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)


class UltralyticsYOLODetector(DetectorBackend):
    """Real Ultralytics YOLO PyTorch/ONNX detector backend (lazy-loaded)."""

    def __init__(self, weights_map: dict[str, str] | None = None) -> None:
        self._weights_map = weights_map or {
            "nano": "yolov8n.pt",
            "small": "yolov8s.pt",
            "medium": "yolov8m.pt",
        }
        self._models: dict[str, object] = {}

    def _get_model(self, variant: str):
        if variant not in self._models:
            from ultralytics import YOLO  # type: ignore

            self._models[variant] = YOLO(self._weights_map.get(variant, "yolov8n.pt"))
        return self._models[variant]

    def infer(
        self,
        frame: np.ndarray,
        action: DetectorAction,
        profile: DeviceProfile,
        ground_truth: Sequence[Detection] = (),
    ) -> InferenceResult:
        import time

        model = self._get_model(action.model_variant)
        device = "cuda:0" if action.processor_target == ProcessorTarget.GPU else "cpu"
        half = action.precision == "fp16" and device.startswith("cuda")

        t0 = time.perf_counter()
        results = model.predict(
            source=frame,
            imgsz=action.input_resolution,
            device=device,
            half=half,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        h, w = frame.shape[:2]
        dets: list[Detection] = []
        if results:
            boxes = results[0].boxes
            if boxes is not None:
                for xyxy, conf, cls_id in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy(),
                ):
                    dets.append(
                        Detection(
                            bbox_xyxy=(
                                float(xyxy[0] / w),
                                float(xyxy[1] / h),
                                float(xyxy[2] / w),
                                float(xyxy[3] / h),
                            ),
                            confidence=float(conf),
                            class_id=int(cls_id),
                        )
                    )
        gflops = _VARIANT_GFLOPS.get(action.model_variant, 28.6) * (action.input_resolution / 640.0) ** 2
        return InferenceResult(detections=dets, latency_ms=latency_ms, gflops=gflops, skipped=False)
