"""Reproducible YOLO training for fabric defect detection.

Wraps the Ultralytics training run that produced Training_Code/best.pt so the
model can be retrained from a Roboflow-style export (the existing dataset was
`fabric inspection.v2i.yolo26`, 3 classes: color_stain, hole, oil_stain).

Usage
-----
python train.py --data path/to/data.yaml --model yolo26s.pt --epochs 100 --imgsz 640

# Resume the shipped run's recipe from scratch:
python train.py --data dataset/data.yaml --name v2_yolo26s --epochs 100

# Validate an existing checkpoint instead of training:
python train.py --data dataset/data.yaml --weights Training_Code/best.pt --val-only

Notes
-----
* Requires `ultralytics` (and a torch build). Install with:
      pip install ultralytics
* `--data` points at a YOLO data.yaml with train/val/test paths and `names`.
* imgsz 640 matches the deployed inference size in test_model.py / edge_service.
"""
from __future__ import annotations

import argparse
from pathlib import Path

EXPECTED_CLASSES = ["color_stain", "hole", "oil_stain"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train/validate the fabric-defect YOLO model.")
    p.add_argument("--data", type=Path, required=True, help="Path to YOLO data.yaml")
    p.add_argument("--model", default="yolo26s.pt",
                   help="Base model or .yaml to train from (default: yolo26s.pt)")
    p.add_argument("--weights", type=Path, default=None,
                   help="Existing weights for --val-only")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="e.g. 0 for GPU 0, or 'cpu'")
    p.add_argument("--project", default="runs/fabric")
    p.add_argument("--name", default="yolo26s_train")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--val-only", action="store_true",
                   help="Only run validation on --weights (or best from --name)")
    p.add_argument("--export", default=None,
                   help="Export format after training, e.g. onnx / openvino")
    return p.parse_args()


def _check_dataset(data_yaml: Path) -> None:
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")
    try:
        import yaml  # ships with ultralytics
        cfg = yaml.safe_load(data_yaml.read_text())
        names = cfg.get("names")
        if isinstance(names, dict):
            names = list(names.values())
        if names and sorted(names) != sorted(EXPECTED_CLASSES):
            print(f"[warn] classes {names} differ from deployed model "
                  f"{EXPECTED_CLASSES}; edge_service class names may need updating.")
    except Exception as e:  # non-fatal: let ultralytics do the strict parse
        print(f"[warn] could not pre-validate data.yaml: {e}")


def main() -> None:
    args = parse_args()
    _check_dataset(args.data)

    from ultralytics import YOLO  # imported here so --help works without torch

    if args.val_only:
        weights = args.weights or Path(args.project) / args.name / "weights" / "best.pt"
        print(f"[val] loading {weights}")
        model = YOLO(str(weights))
        metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=args.device)
        print(f"[val] mAP50-95={metrics.box.map:.4f}  mAP50={metrics.box.map50:.4f}")
        return

    print(f"[train] model={args.model} data={args.data} epochs={args.epochs}")
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
    )
    metrics = model.val()
    print(f"[train] best mAP50-95={metrics.box.map:.4f}  mAP50={metrics.box.map50:.4f}")

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"[train] best weights -> {best}")
    print("        copy to Training_Code/best.pt to deploy with the edge service.")

    if args.export:
        print(f"[export] format={args.export}")
        YOLO(str(best)).export(format=args.export, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
