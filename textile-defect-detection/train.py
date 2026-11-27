"""
train.py
--------
Fine-tunes a YOLO detector (transfer learning from COCO weights) on fabric defects.

Usage:
    python train.py --data datasets/synthetic/data.yaml --epochs 50
    python train.py --data datasets/aitex/data.yaml --model yolo11s.pt --epochs 150 --imgsz 640

The best weights end up in  runs/textile/<name>/weights/best.pt
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolo11n.pt",
                    help="yolo11n.pt (fastest) | yolo11s.pt | yolo11m.pt (more accurate)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-fit GPU memory")
    ap.add_argument("--name", default="exp")
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience")
    ap.add_argument("--device", default="auto", help="auto | mps (Apple GPU) | cpu | 0 (NVIDIA)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if a.device != "auto":
        device = int(a.device) if a.device.isdigit() else a.device
    print(f"Training on: {device}")

    model = YOLO(a.model)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=device,
        project=str(Path("runs/textile").resolve()),
        name=a.name,
        patience=a.patience,
        workers=a.workers,
        # --- augmentations that suit textiles -------------------------------
        fliplr=0.5, flipud=0.5,       # fabric has no "up" direction
        degrees=0.0,                  # keep warp/weft lines axis-aligned
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,  # different dyes & lighting
        mosaic=1.0, mixup=0.1,
        scale=0.3, translate=0.1,
        close_mosaic=10,
        plots=True,
    )

    metrics = model.val(data=a.data, split="test" if _has_test(a.data) else "val")
    print("\n=== Final metrics ===")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"\nBest weights: {model.trainer.best}")


def _has_test(yaml_path):
    try:
        import yaml
        from pathlib import Path
        d = yaml.safe_load(open(yaml_path))
        p = Path(d.get("path", Path(yaml_path).parent)) / d.get("test", "")
        return bool(d.get("test")) and p.exists() and any(p.iterdir())
    except Exception:
        return False


if __name__ == "__main__":
    main()
