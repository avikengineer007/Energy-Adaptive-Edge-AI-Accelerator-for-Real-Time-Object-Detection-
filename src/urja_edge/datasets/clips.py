"""Dataset loaders: synthetic varying-complexity clips and COCO/video clip loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from urja_edge.pipeline import Detection


@dataclass(frozen=True)
class FrameItem:
    """Single video/dataset frame with normalized ground-truth detections."""

    frame_idx: int
    image: np.ndarray
    ground_truth: list[Detection]
    scenario: str  # empty | sparse | crowded


class SyntheticSceneDataset:
    """Deterministic driving/surveillance clip generator with empty, sparse, and crowded phases."""

    def __init__(
        self,
        num_frames: int = 180,
        width: int = 640,
        height: int = 480,
        scenarios: Sequence[str] = ("empty", "sparse", "crowded"),
        seed: int = 42,
    ) -> None:
        self._num_frames = num_frames
        self._width = width
        self._height = height
        self._scenarios = list(scenarios) if scenarios else ["sparse"]
        self._seed = seed

    def __len__(self) -> int:
        return self._num_frames

    def __iter__(self) -> Iterator[FrameItem]:
        rng = np.random.default_rng(self._seed)
        seg_len = max(1, self._num_frames // len(self._scenarios))

        # Track persistent objects per scenario segment for smooth motion
        objs: list[list[float]] = []  # [cx, cy, w, h, vx, vy, cls_id]
        current_scen = None

        for idx in range(self._num_frames):
            scen_idx = min(idx // seg_len, len(self._scenarios) - 1)
            scen = self._scenarios[scen_idx]

            if scen != current_scen:
                current_scen = scen
                objs = []
                count = 0 if scen == "empty" else (3 if scen == "sparse" else 11)
                for c in range(count):
                    cx = float(rng.uniform(0.12, 0.88))
                    cy = float(rng.uniform(0.18, 0.85))
                    w = float(rng.uniform(0.05, 0.14))
                    h = float(rng.uniform(0.06, 0.18))
                    vx = float(rng.uniform(-0.012, 0.012))
                    vy = float(rng.uniform(-0.006, 0.006))
                    cls_id = int(c % 3)
                    objs.append([cx, cy, w, h, vx, vy, float(cls_id)])

            img = np.full((self._height, self._width, 3), 38, dtype=np.uint8)
            # Subtle background road/horizon texture
            cv2.line(img, (0, self._height // 3), (self._width, self._height // 3), (70, 70, 75), 2)

            gts: list[Detection] = []
            for o in objs:
                o[0] += o[4]
                o[1] += o[5]
                if o[0] < 0.06 or o[0] > 0.94:
                    o[4] = -o[4]
                    o[0] = float(np.clip(o[0], 0.06, 0.94))
                if o[1] < 0.10 or o[1] > 0.92:
                    o[5] = -o[5]
                    o[1] = float(np.clip(o[1], 0.10, 0.92))

                x1 = float(np.clip(o[0] - o[2] * 0.5, 0.0, 0.98))
                y1 = float(np.clip(o[1] - o[3] * 0.5, 0.0, 0.98))
                x2 = float(np.clip(o[0] + o[2] * 0.5, x1 + 0.01, 1.0))
                y2 = float(np.clip(o[1] + o[3] * 0.5, y1 + 0.01, 1.0))
                cls_id = int(o[6])
                color = [(60, 180, 240), (80, 220, 100), (220, 110, 80)][cls_id % 3]
                cv2.rectangle(
                    img,
                    (int(x1 * self._width), int(y1 * self._height)),
                    (int(x2 * self._width), int(y2 * self._height)),
                    color,
                    -1,
                )
                gts.append(Detection((x1, y1, x2, y2), 1.0, cls_id))

            yield FrameItem(frame_idx=idx, image=img, ground_truth=gts, scenario=scen)


class COCOVideoClipDataset:
    """Loads a local COCO-annotated image subset for evaluation."""

    def __init__(self, images_dir: str | Path, annotations_json: str | Path, max_frames: int = 200) -> None:
        self._images_dir = Path(images_dir)
        data = json.loads(Path(annotations_json).read_text(encoding="utf-8"))
        self._images = data.get("images", [])[:max_frames]
        anns_by_img: dict[int, list[dict]] = {}
        for ann in data.get("annotations", []):
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)
        self._anns_by_img = anns_by_img

    def __len__(self) -> int:
        return len(self._images)

    def __iter__(self) -> Iterator[FrameItem]:
        for idx, info in enumerate(self._images):
            img_path = self._images_dir / info["file_name"]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            gts: list[Detection] = []
            for ann in self._anns_by_img.get(int(info["id"]), []):
                bx, by, bw, bh = ann["bbox"]
                gts.append(
                    Detection(
                        bbox_xyxy=(
                            float(np.clip(bx / w, 0.0, 1.0)),
                            float(np.clip(by / h, 0.0, 1.0)),
                            float(np.clip((bx + bw) / w, 0.0, 1.0)),
                            float(np.clip((by + bh) / h, 0.0, 1.0)),
                        ),
                        confidence=1.0,
                        class_id=int(ann["category_id"]),
                    )
                )
            scen = "empty" if not gts else ("sparse" if len(gts) <= 4 else "crowded")
            yield FrameItem(frame_idx=idx, image=img, ground_truth=gts, scenario=scen)
