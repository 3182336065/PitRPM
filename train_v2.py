"""Second-round training: larger YOLO11x-seg + milder augmentation for small pits."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    ap.add_argument("--model", type=str, default="yolo11x-seg.pt")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--name", type=str, default="pit_yolo11x_seg_v2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=35)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        workers=args.workers,
        patience=args.patience,
        optimizer="AdamW",
        lr0=8e-4,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5,
        weight_decay=0.04,
        # milder augs — pits are tiny; heavy mosaic/rotation hurt recall
        mosaic=0.3,
        mixup=0.0,
        copy_paste=0.15,
        degrees=5,
        translate=0.05,
        scale=0.25,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.005,
        hsv_s=0.2,
        hsv_v=0.2,
        close_mosaic=20,
        amp=True,
        plots=True,
        save=True,
        save_period=20,
        overlap_mask=True,
        mask_ratio=2,
        conf=0.2,
        iou=0.5,
        dropout=0.1,
    )


if __name__ == "__main__":
    main()
