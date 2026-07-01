"""Shared camera layer for the whole MagicQC system.

One implementation per physical camera, reused by every tool that needs frames:
  * Training_Code/capture.py     - dataset collection (live preview + ROI + save)
  * Training_Code/test_model.py  - live model testing
  * edge_service/                - live inference pipeline

Cameras are exclusive hardware: only one process may open a given camera at a
time. `camera_lock()` enforces this with a NON-BLOCKING OS advisory lock, so a
second tool that asks for a busy camera fails fast with `CameraBusyError`
instead of hanging or throwing a cryptic SDK error. The OS releases the lock
automatically on process exit, so a crash never leaves a stale lock.

Camera readers yield RAW BGR uint8 frames via `frames()`. ROI cropping is the
caller's concern (capture.py draws the ROI live; the edge service applies a
saved ROI) — use `apply_roi()` for that.
"""
from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

ROI = Tuple[int, int, int, int]  # x, y, w, h

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# ROI helpers (shared format across capture / test / edge)
# --------------------------------------------------------------------------- #
def load_roi(roi_path: Path) -> Optional[ROI]:
    roi_path = Path(roi_path)
    if not roi_path.exists():
        return None
    data = json.loads(roi_path.read_text())
    return tuple(data["roi"])  # type: ignore[return-value]


def save_roi(roi_path: Path, roi: ROI) -> None:
    Path(roi_path).write_text(json.dumps({"roi": list(roi)}, indent=2))


def apply_roi(frame: np.ndarray, roi: Optional[ROI]) -> np.ndarray:
    if roi is None:
        return frame
    x, y, w, h = roi
    return frame[y:y + h, x:x + w]


# --------------------------------------------------------------------------- #
# Non-blocking exclusive camera access
# --------------------------------------------------------------------------- #
class CameraError(RuntimeError):
    """Base class for camera problems the operator can act on."""


class CameraBusyError(CameraError):
    """Raised when a camera is already opened by another process."""


class CameraUnavailableError(CameraError):
    """Raised when a camera SDK/driver is missing or no device is present."""


@contextmanager
def camera_lock(kind: str, dev_index: int = 0):
    """Take a process-wide, non-blocking lock for a physical camera.

    Raises CameraBusyError immediately if another process already holds it.
    """
    lock_path = os.path.join(tempfile.gettempdir(),
                             f"magicqc_cam_{kind}_{dev_index}.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    # Ensure at least one byte exists so the lock region is well-defined.
    if os.fstat(fd).st_size == 0:
        os.write(fd, b"\0")
    os.lseek(fd, 0, os.SEEK_SET)

    busy_msg = (f"Camera '{kind}' (device {dev_index}) is already in use by "
                f"another process (capture / test_model / edge service). "
                f"Stop that process first.")

    locked = False
    is_windows = platform.system() == "Windows"
    try:
        if is_windows:
            import msvcrt
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError:
                raise CameraBusyError(busy_msg)
        else:
            import fcntl
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError:
                raise CameraBusyError(busy_msg)
        yield
    finally:
        if locked:
            try:
                if is_windows:
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


# --------------------------------------------------------------------------- #
# Camera readers (yield RAW frames)
# --------------------------------------------------------------------------- #
class OakCamera:
    """Luxonis OAK-1-W via DepthAI 3.x. Yields raw BGR frames."""

    def __init__(self, resolution: Tuple[int, int] = (1920, 1080),
                 dev_index: int = 0):
        self.resolution = resolution
        self.dev_index = dev_index  # kept for lock keying / API symmetry

    def frames(self) -> Iterator[np.ndarray]:
        try:
            import depthai as dai  # local import: only when actually used
        except ImportError as e:
            raise CameraUnavailableError(
                "DepthAI is not installed, so the OAK-D camera cannot be used. "
                "Install it with: pip install depthai"
            ) from e
        with camera_lock("oak", self.dev_index):
            try:
                device = dai.Device(dai.UsbSpeed.HIGH)
            except Exception as e:  # depthai raises RuntimeError when no device
                raise CameraUnavailableError(
                    f"No OAK-D device found or it could not be opened: {e}"
                ) from e
            with dai.Pipeline(device) as pipeline:
                cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                cam_out = cam.requestOutput(tuple(self.resolution))
                q = cam_out.createOutputQueue()
                pipeline.start()
                while pipeline.isRunning():
                    yield q.get().getCvFrame()


def _import_mvsdk():
    """Import the MindVision SDK wrapper (mvsdk.py, sibling of this module).
    Importing it loads the native MVCAMSDK DLL/.so."""
    import sys
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    try:
        import mvsdk
        return mvsdk
    except ImportError as e:
        raise CameraUnavailableError(
            "mvsdk.py not found next to the project root, so the MindVision "
            "camera cannot be used."
        ) from e
    except OSError as e:
        # Native MVCAMSDK_X64.dll / libMVSDK.so failed to load.
        raise CameraUnavailableError(
            "MindVision SDK/driver not found (could not load MVCAMSDK). "
            "Install the MindVision SDK/driver on this machine first."
        ) from e


class MindVisionCamera:
    """MindVision industrial camera via mvsdk.py. Yields raw BGR frames.

    Follows MindVision's standard continuous-grab pattern: enumerate -> init ->
    set ISP output to BGR8 (or MONO8 for mono sensors) -> CameraPlay -> loop of
    GetImageBuffer/ImageProcess/ReleaseImageBuffer. Mono frames are expanded to
    3 channels so downstream code is format-agnostic.
    """

    def __init__(self, exposure_ms: float = 30.0, dev_index: int = 0,
                 fps: float = 0.0):
        self.exposure_ms = exposure_ms
        self.dev_index = dev_index
        self.fps = fps  # optional software throttle; 0 = camera's own rate

    def frames(self) -> Iterator[np.ndarray]:
        from ctypes import c_ubyte

        mvsdk = _import_mvsdk()

        with camera_lock("mindvision", self.dev_index):
            dev_list = mvsdk.CameraEnumerateDevice()
            if not dev_list:
                raise CameraUnavailableError("No MindVision camera found.")
            if self.dev_index >= len(dev_list):
                raise CameraUnavailableError(
                    f"MindVision device index {self.dev_index} out of range "
                    f"({len(dev_list)} camera(s) found).")
            dev_info = dev_list[self.dev_index]

            hcam = mvsdk.CameraInit(dev_info, -1, -1)
            cap = mvsdk.CameraGetCapability(hcam)
            mono = cap.sIspCapacity.bMonoSensor != 0

            mvsdk.CameraSetIspOutFormat(
                hcam,
                mvsdk.CAMERA_MEDIA_TYPE_MONO8 if mono else mvsdk.CAMERA_MEDIA_TYPE_BGR8,
            )
            mvsdk.CameraSetTriggerMode(hcam, 0)          # continuous acquisition
            mvsdk.CameraSetAeState(hcam, 0)              # manual exposure
            mvsdk.CameraSetExposureTime(hcam, self.exposure_ms * 1000)  # us
            mvsdk.CameraPlay(hcam)

            channels = 1 if mono else 3
            buf_size = (cap.sResolutionRange.iWidthMax
                        * cap.sResolutionRange.iHeightMax * channels)
            p_frame_buffer = mvsdk.CameraAlignMalloc(buf_size, 16)

            is_windows = platform.system() == "Windows"
            delay = 1.0 / self.fps if self.fps > 0 else 0

            try:
                while True:
                    try:
                        p_raw, head = mvsdk.CameraGetImageBuffer(hcam, 2000)
                    except mvsdk.CameraException as e:
                        if e.error_code == mvsdk.CAMERA_STATUS_TIME_OUT:
                            continue
                        raise
                    mvsdk.CameraImageProcess(hcam, p_raw, p_frame_buffer, head)
                    mvsdk.CameraReleaseImageBuffer(hcam, p_raw)
                    if is_windows:
                        mvsdk.CameraFlipFrameBuffer(p_frame_buffer, head, 1)

                    data = (c_ubyte * head.uBytes).from_address(p_frame_buffer)
                    frame = np.frombuffer(bytes(data), dtype=np.uint8).reshape(
                        (head.iHeight, head.iWidth, channels))
                    if mono:
                        frame = np.repeat(frame, 3, axis=2)  # -> BGR-like 3ch

                    yield frame
                    if delay:
                        time.sleep(delay)
            finally:
                mvsdk.CameraAlignFree(p_frame_buffer)
                mvsdk.CameraUnInit(hcam)


def open_camera(kind: str, **kw):
    """Factory: return the raw-frame camera reader for `kind`."""
    kind = kind.lower()
    if kind == "oak":
        return OakCamera(resolution=kw.get("resolution", (1920, 1080)),
                         dev_index=kw.get("dev_index", 0))
    if kind == "mindvision":
        return MindVisionCamera(exposure_ms=kw.get("exposure_ms", 30.0),
                                dev_index=kw.get("dev_index", 0),
                                fps=kw.get("fps", 0.0))
    raise ValueError(f"Unknown camera kind: {kind!r} (use 'oak' or 'mindvision')")
