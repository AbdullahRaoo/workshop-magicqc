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
from cameras import CameraError, apply_roi, load_roi, open_camera


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Run a trained YOLO .pt model live on an OAK-D / MindVision "
                    "camera, or on saved images (--no-live)."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=script_dir / "best.pt",
        help="Path to trained YOLO weights (default: best.pt next to this script).",
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=script_dir / "dataset" / "raw",
        help="Folder of source images (default: dataset/raw). Only used in image mode.",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Specific frames to test. Either frame numbers (e.g. 32 15) or paths.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        help="How many of the most recent images to test (default: 10). Only used in image mode.",
    )
    parser.add_argument(
        "--camera",
        choices=["oak", "mindvision"],
        default=None,
        help="Which camera to use for live mode (required unless --no-live).",
    )
    parser.add_argument(
        "--oak-resolution",
        type=int,
        nargs=2,
        default=(1920, 1080),
        metavar=("W", "H"),
        help="OAK capture resolution (default: 1920 1080).",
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
        default=script_dir / "roi.json",
        help="Path to ROI config file (default: roi.json next to this script).",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="Ignore saved ROI; run inference on full frames.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated frames to disk (only show live).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=script_dir / "dataset" / "test_results",
        help="Folder to save annotated images (default: dataset/test_results).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (default: 0.25).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference input size (default: 640 — must match training).",
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="Disable live OAK camera; only test on saved images.",
    )
    args = parser.parse_args()

    # ---- Validate inputs (before the expensive model load) ----
    if not args.no_live and not args.camera:
        raise SystemExit("--camera {oak,mindvision} is required for live mode "
                         "(or pass --no-live to test on saved images).")
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    # ---- Load model ----
    from ultralytics import YOLO  # imported here so --help works without torch

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.weights}")
    model = YOLO(str(args.weights))
    print(f"Classes: {model.names}")

    total_detections = 0
    frame_count = 0
    per_class = {name: 0 for name in model.names.values()}

    # ==================================================================
    # MODE 1 (default): Live camera (OAK-D or MindVision) via cameras.py
    # ==================================================================
    if not args.no_live:
        # Load ROI (mirrors capture.py behaviour)
        roi = None
        if not args.no_roi:
            roi = load_roi(args.roi_file)
            if roi is not None:
                print(f"Using ROI from {args.roi_file}: x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")
            else:
                print("No ROI set. Running inference on full frames.")

        print(f"\nInitializing {args.camera} camera")
        camera = open_camera(
            args.camera,
            resolution=tuple(args.oak_resolution),
            exposure_ms=args.mv_exposure_ms,
            dev_index=args.mv_device,
        )

        title = f"{args.camera.upper()} Detection"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1280, 720)
        print(f"Live {args.camera} inference running — press 'q' to quit, "
              f"'s' to save a snapshot\n")

        fps_start = time.monotonic()
        fps_frames = 0

        frames = camera.frames()
        try:
            with contextlib.closing(frames):
                for raw in frames:
                    # Apply ROI crop (same region used during dataset capture)
                    inference_frame = apply_roi(raw, roi) if roi is not None else raw

                    result = model.predict(
                        source=inference_frame,
                        conf=args.conf,
                        imgsz=args.imgsz,
                        verbose=False,
                    )[0]

                    boxes = result.boxes
                    n_det = len(boxes) if boxes is not None else 0
                    total_detections += n_det
                    frame_count += 1
                    fps_frames += 1

                    # Per-class counting
                    if n_det:
                        for cls_id in boxes.cls.tolist():
                            name = model.names[int(cls_id)]
                            per_class[name] += 1

                    # Annotated frame from YOLO (drawn on the inference_frame)
                    annotated = result.plot()

                    # If ROI was used, composite annotated crop back for display
                    if roi is not None:
                        display = raw.copy()
                        x, y, w, h = roi
                        display[y:y + h, x:x + w] = annotated
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    else:
                        display = annotated

                    # FPS overlay
                    elapsed = time.monotonic() - fps_start
                    if elapsed >= 1.0:
                        fps = fps_frames / elapsed
                        fps_start = time.monotonic()
                        fps_frames = 0
                    else:
                        fps = fps_frames / max(elapsed, 0.001)
                    cv2.putText(
                        display, f"FPS: {fps:.1f} | Detections: {n_det}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                    )

                    cv2.imshow(title, display)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    # Manual snapshot save
                    if key == ord("s"):
                        snap_path = args.out / f"frame_{args.camera}_{frame_count:04d}.jpg"
                        cv2.imwrite(str(snap_path), annotated)
                        print(f"  [snapshot] saved {snap_path.name}")
        except CameraError as e:
            raise SystemExit(f"[camera] {e}")
        finally:
            cv2.destroyAllWindows()

    # ==================================================================
    # MODE 2: Static images from disk  (use --no-live)
    # ==================================================================
    else:
        if not args.src.is_dir():
            raise SystemExit(f"Source folder not found: {args.src}")

        if args.images:
            images = []
            for item in args.images:
                p = Path(item)
                if not p.is_absolute() and not p.exists():
                    if item.isdigit():
                        p = args.src / f"frame_{int(item):04d}.jpg"
                    else:
                        p = args.src / item
                if not p.exists():
                    raise SystemExit(f"Image not found: {p}")
                images.append(p)
        else:
            images = sorted(args.src.glob("frame_*.jpg"))[-args.n:]

        if not images:
            raise SystemExit(f"No frame_*.jpg images found in {args.src}")

        print(f"Testing on {len(images)} images:  {images[0].name} ... {images[-1].name}")
        print(f"Saving annotated frames to {args.out}\n")

        for img_path in images:
            result = model.predict(
                source=str(img_path),
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]

            boxes = result.boxes
            n_det = len(boxes) if boxes is not None else 0
            total_detections += n_det
            frame_count += 1

            if n_det:
                summary = []
                for cls_id, conf_val in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                    name = model.names[int(cls_id)]
                    per_class[name] += 1
                    summary.append(f"{name} {conf_val:.2f}")
                print(f"  {img_path.name}: {n_det} detections  ->  {', '.join(summary)}")
            else:
                print(f"  {img_path.name}: no detections")

            annotated = result.plot()
            if not args.no_save:
                out_path = args.out / img_path.name
                cv2.imwrite(str(out_path), annotated)

            cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Detection", 1280, 720)
            cv2.imshow("Detection", annotated)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break

        cv2.destroyAllWindows()

    # ---- Summary ----
    print("\n=== Summary ===")
    print(f"Total detections across {frame_count} frames: {total_detections}")
    for name, count in per_class.items():
        if count:
            print(f"  {name}: {count}")
    if not args.no_save:
        print(f"\nAnnotated images saved in: {args.out.resolve()}")


if __name__ == "__main__":
    main()
