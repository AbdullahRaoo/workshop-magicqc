"""Defect detector for the edge service.

YoloDetector loads the trained best.pt via Ultralytics and returns a
list[Detection] for a given BGR frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from events import Detection

CLASS_NAMES = ["color_stain", "hole", "oil_stain"]


class YoloDetector:
    def __init__(self, weights: Path, conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO  # local import: only when used
        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz
        self.names = self.model.names

    def detect(self, frame: np.ndarray) -> List[Detection]:
        res = self.model.predict(source=frame, conf=self.conf,
                                 imgsz=self.imgsz, verbose=False)[0]
        out: List[Detection] = []
        boxes = res.boxes
        if boxes is None:
            return out
        for b in boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            cls_id = int(b.cls[0].item())
            out.append(Detection(
                cls=self.names[cls_id],
                confidence=round(float(b.conf[0].item()), 4),
                bbox=[x1, y1, x2, y2],
                area=max(0, (x2 - x1)) * max(0, (y2 - y1)),
            ))
        return out


def build_detector(kind: str, **kw):
    kind = kind.lower()
    if kind == "yolo":
        return YoloDetector(weights=kw["weights"], conf=kw.get("conf", 0.25),
                            imgsz=kw.get("imgsz", 640))
    raise ValueError(f"Unknown detector kind: {kind!r}")
