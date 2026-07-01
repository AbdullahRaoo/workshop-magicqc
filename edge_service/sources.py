"""Frame sources for the edge service (real cameras only).

The service runs on the real inspection line, so the only sources are the two
supported cameras, provided by the shared repo-root `cameras.py` layer (also
used by capture.py / test_model.py). Each source yields BGR frames cropped to
the saved ROI before inference.
"""
from __future__ import annotations

import os
import sys
from typing import Iterator, Optional

import numpy as np

# Reuse the single shared camera layer (repo root, sibling of edge_service/).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cameras import (  # noqa: E402
    CameraBusyError,
    CameraError,
    CameraUnavailableError,
    MindVisionCamera,
    OakCamera,
    ROI,
    apply_roi,
    load_roi,
)

__all__ = ["CameraBusyError", "CameraError", "CameraUnavailableError",
           "apply_roi", "load_roi", "build_source"]


class _RoiCameraSource:
    """Wraps a shared raw-frame camera reader (OakCamera / MindVisionCamera) and
    applies the saved ROI so the inference loop sees only the fabric region."""

    def __init__(self, camera, roi: Optional[ROI] = None):
        self.camera = camera
        self.roi = roi

    def frames(self) -> Iterator[np.ndarray]:
        for raw in self.camera.frames():
            yield apply_roi(raw, self.roi)


def build_source(kind: str, **kw):
    kind = kind.lower()
    if kind == "oak":
        cam = OakCamera(resolution=kw.get("resolution", (1920, 1080)),
                        dev_index=kw.get("dev_index", 0))
        return _RoiCameraSource(cam, roi=kw.get("roi"))
    if kind == "mindvision":
        cam = MindVisionCamera(exposure_ms=kw.get("exposure_ms", 30.0),
                               dev_index=kw.get("dev_index", 0))
        return _RoiCameraSource(cam, roi=kw.get("roi"))
    raise ValueError(f"Unknown source kind: {kind!r} (use 'oak' or 'mindvision')")
