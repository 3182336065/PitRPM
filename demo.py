"""Run PitRPM on the bundled demo fields and report detection and geometry.

usage: python demo.py [--weights weights/yolo11x_seg_fold2.pt] [--conf 0.25]

For each field in data/*.npz this script
  1. builds the three-channel input (height, depth residual, gradient),
  2. runs YOLO11x-seg instance segmentation,
  3. measures projected area and depth on the original height field,
  4. matches predictions to the reference masks (Hungarian, mask IoU >= 0.3)
     and prints per-field and pooled precision, recall, F1, mIoU and the
     relative errors of area, maximum depth and mean depth.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Windows: torch and numpy ship different libiomp5md.dll copies
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from measure import estimate_background, measure_instance
from prepare_dataset import build_multimodal_image

ROOT = Path(__file__).resolve().parent
KEYS = ("area", "max_depth", "mean_depth")


def load_field(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    d = np.load(path)
    return d["z"].astype(np.float32), d["labels"].astype(np.int32), float(d["pixel_size_um"]) * 1e-3


def masks_from_result(result, h: int, w: int) -> list[np.ndarray]:
    if result.masks is None:
        return []
    out = []
    for m in result.masks.data.cpu().numpy():
        out.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5)
    return out


def match(gt: list[np.ndarray], pr: list[np.ndarray], thr: float = 0.3):
    if not gt or not pr:
        return [], list(range(len(gt))), list(range(len(pr)))
    iou = np.zeros((len(gt), len(pr)), dtype=np.float32)
    for i, g in enumerate(gt):
        for j, p in enumerate(pr):
            inter = np.logical_and(g, p).sum()
            union = g.sum() + p.sum() - inter
            iou[i, j] = inter / union if union else 0.0
    ri, ci = linear_sum_assignment(-iou)
    pairs, ug, up = [], set(), set()
    for r, c in zip(ri, ci):
        if iou[r, c] >= thr:
            pairs.append((int(r), int(c), float(iou[r, c])))
            ug.add(int(r))
            up.add(int(c))
    return pairs, [i for i in range(len(gt)) if i not in ug], [j for j in range(len(pr)) if j not in up]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "yolo11x_seg_fold2.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    meta = json.loads((ROOT / "data" / "index.json").read_text())
    tp = fp = fn = 0
    ious, area_re, maxd_re, meand_re = [], [], [], []
    print(f"{'field':9} {'n_ref':>5} {'n_pred':>6} {'TP':>3} {'FP':>3} {'FN':>3}")
    for npz in sorted((ROOT / "data").glob("*.npz")):
        name = npz.stem
        z, lab, px = load_field(npz)
        h, w = z.shape
        img = build_multimodal_image(z, px)
        tmp = ROOT / "_tmp_demo.png"
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        buf.tofile(str(tmp))
        res = model.predict(source=str(tmp), conf=args.conf, iou=0.5, imgsz=args.imgsz,
                            verbose=False, retina_masks=True)[0]
        pm = masks_from_result(res, h, w)
        bg = estimate_background(z, px)
        gt_ids = [i for i in np.unique(lab) if i > 0]
        gm = [lab == i for i in gt_ids]
        # keep measured predictions only
        keep = [m for m in pm if measure_instance(m, z, bg, px)]
        pairs, miss, fps = match(gm, keep)
        tp += len(pairs); fn += len(miss); fp += len(fps)
        for gi, pi, ov in pairs:
            ious.append(ov)
            g = measure_instance(gm[gi], z, bg, px)
            p = measure_instance(keep[pi], z, bg, px)
            for k, store in zip(KEYS, (area_re, maxd_re, meand_re)):
                if g[k] > 0:
                    store.append(abs(p[k] - g[k]) / g[k])
        print(f"{name:9} {len(gm):5d} {len(keep):6d} {len(pairs):3d} {len(fps):3d} {len(miss):3d}")
    tmp = ROOT / "_tmp_demo.png"
    if tmp.exists():
        tmp.unlink()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    print("\npooled")
    print(f"  precision {p:.3f}  recall {r:.3f}  F1 {2*p*r/(p+r) if p+r else 0:.3f}")
    print(f"  matched-mask mIoU {np.mean(ious):.3f}")
    print(f"  area RE {np.mean(area_re):.3f}  max-depth RE {np.mean(maxd_re):.4f}  "
          f"mean-depth RE {np.mean(meand_re):.3f}")
    print("\nNote: these six fields are the test fields of outer fold 2, so the bundled "
          "fold-2 weights have not seen them during training or model selection.")


if __name__ == "__main__":
    main()
