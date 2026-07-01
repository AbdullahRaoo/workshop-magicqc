"""Shared defect-event schema used by the edge service and (mirrored by) the backend.

Keeping the shape in one place means the edge producer and the Django ingest
endpoint never drift apart. A single frame produces one FrameEvent, which
contains zero or more Detections.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
from dataclasses import dataclass, field
from typing import List


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


@dataclass
class Detection:
    cls: str          # class name, e.g. "hole" / "color_stain" / "oil_stain"
    confidence: float
    bbox: List[int]   # [x1, y1, x2, y2] in ROI pixel coords
    area: int         # bbox area in px, handy for severity ranking


@dataclass
class FrameEvent:
    roll_id: str
    frame_id: int
    timestamp: str = field(default_factory=_utc_now_iso)
    detections: List[Detection] = field(default_factory=list)

    @property
    def defect_count(self) -> int:
        return len(self.detections)

    @property
    def verdict(self) -> str:
        return "FAIL" if self.detections else "PASS"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["defect_count"] = self.defect_count
        d["verdict"] = self.verdict
        return d
