import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

import cv2

# Reuse the single shared camera layer at the repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from cameras import CameraError, apply_roi, load_roi, open_camera, save_roi


def next_index(out_dir: Path) -> int:
    existing = sorted(out_dir.glob("frame_*.jpg"))
    if not existing:
        return 0
    return int(existing[-1].stem.split("_")[1]) + 1


def select_roi(frame):
    window = "Select fabric ROI"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    print("Drag a rectangle around the fabric, then press ENTER. Press 'c' to cancel.")
    x, y, w, h = cv2.selectROI(window, frame, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(window)
    if w == 0 or h == 0:
        return None
    return (int(x), int(y), int(w), int(h))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture frames from an OAK-D or MindVision camera for a YOLO "
                    "dataset (manual 's' + optional auto-interval)."
    )
    parser.add_argument(
        "--camera",
        choices=["oak", "mindvision"],
        required=True,
        help="Which camera to use (required).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dataset/anomly_dataset"),
        help="Output folder for JPEGs (default: dataset/anomly_dataset).",
    )
    parser.add_argument(
        "--auto",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Also auto-save every N seconds (in addition to manual 's').",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1920, 1080),
        metavar=("W", "H"),
        help="Capture resolution (OAK only; default: 1920 1080).",
    )
    parser.add_argument(
        "--mv-exposure-ms",
        type=float,
        default=30.0,
        help="MindVision manual exposure in ms (default: 30).",
    )
    parser.add_argument(
        "--mv-device",
        type=int,
        default=0,
        help="MindVision device index when multiple cameras (default: 0).",
    )
    parser.add_argument(
        "--roi-file",
        type=Path,
        default=Path(__file__).with_name("roi.json"),
        help="Path to ROI config file (default: roi.json next to this script).",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="Ignore saved ROI; save full frames.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    counter = next_index(args.out)
    print(f"Saving to {args.out.resolve()} starting at frame_{counter:04d}.jpg")

    roi = None if args.no_roi else load_roi(args.roi_file)
    if roi is not None:
        print(f"Using ROI from {args.roi_file}: x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")
    else:
        print("No ROI set. Press 'r' in the preview to draw one (saves to roi.json).")

    camera = open_camera(
        args.camera,
        resolution=tuple(args.resolution),
        exposure_ms=args.mv_exposure_ms,
        dev_index=args.mv_device,
    )

    title = f"{args.camera.upper()} Capture"
    print(f"Camera: {args.camera}")
    print("Keys: 's' save  |  'r' (re)select ROI  |  'x' clear ROI  |  'q' quit")
    if args.auto is not None:
        print(f"Auto-save: every {args.auto:.2f}s")

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)

    last_auto = time.monotonic()
    frames = camera.frames()
    try:
        with contextlib.closing(frames):
            for raw in frames:
                view = apply_roi(raw, roi) if roi is not None else raw
                cv2.imshow(title, view)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("r"):
                    new_roi = select_roi(raw)
                    if new_roi is not None:
                        roi = new_roi
                        save_roi(args.roi_file, roi)
                        print(f"ROI set and saved to {args.roi_file}: {roi}")
                    last_auto = time.monotonic()
                    continue

                if key == ord("x"):
                    roi = None
                    if args.roi_file.exists():
                        args.roi_file.unlink()
                    print("ROI cleared.")
                    continue

                reasons = []
                if key == ord("s"):
                    reasons.append("manual")
                if args.auto is not None and (time.monotonic() - last_auto) >= args.auto:
                    reasons.append("auto")
                    last_auto = time.monotonic()

                if reasons:
                    path = args.out / f"frame_{counter:04d}.jpg"
                    cv2.imwrite(str(path), view)
                    print(f"[{'+'.join(reasons)}] saved {path.name} "
                          f"({view.shape[1]}x{view.shape[0]})")
                    counter += 1
    except CameraError as e:
        raise SystemExit(f"[camera] {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
