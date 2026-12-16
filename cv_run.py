"""Specimen-grouped CV run for one outer fold (revision, Reviewer 2 points 1-3).

Train  : YOLO11x-seg on the fold's `fit` specimens with the original train_v2.py
         hyperparameters. Ultralytics picks best.pt and early-stops on the
         `inner_val` specimens only.
Select : the confidence threshold maximising pooled F1 on `inner_val`.
Test   : the outer `test` specimens are predicted once and scored at that
         frozen threshold. Raw low-confidence predictions are stored as
         IoU matrices + per-instance measurements so threshold sweeps and the
         fusion comparison can be recomputed later without re-running models.

Matching, measurement and datum are identical to predict.py / measure.py.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from measure import estimate_background, measure_instance
from predict import masks_from_result
from prepare_dataset import load_sample

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = Path(r"D:\Desktop\paper\pit_detect - 副本\delivery")
PRETRAINED = Path(r"D:\Desktop\paper\pit_detect - 副本\pit_detect - 副本\yolo11x-seg.pt")
RAW_CONF = 0.05      # store everything above this for later sweeps
MATCH_IOU = 0.3      # unchanged from the manuscript
CONF_GRID = np.round(np.arange(0.05, 0.701, 0.01), 2)

# identical to train_v2.py
HYP = dict(optimizer="AdamW", lr0=8e-4, lrf=0.01, cos_lr=True, warmup_epochs=5, weight_decay=0.04,
           mosaic=0.3, mixup=0.0, copy_paste=0.15, degrees=5, translate=0.05, scale=0.25, shear=0.0,
           perspective=0.0, fliplr=0.5, flipud=0.5, hsv_h=0.005, hsv_s=0.2, hsv_v=0.2, close_mosaic=20,
           amp=True, overlap_mask=True, mask_ratio=2, conf=0.2, iou=0.5, dropout=0.1)
# identical to train.py (the YOLO11l-seg comparator in the manuscript)
HYP_L = dict(optimizer="AdamW", lr0=1e-3, lrf=0.01, cos_lr=True, warmup_epochs=3, weight_decay=0.05,
             mosaic=0.8, mixup=0.1, copy_paste=0.3, degrees=15, translate=0.1, scale=0.4, fliplr=0.5,
             flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, close_mosaic=15, amp=True, overlap_mask=True,
             mask_ratio=4, conf=0.25, iou=0.5)
ARCH = {"x": (PRETRAINED, HYP, 120, 35),
        "l": (Path(__file__).resolve().parent / "yolo11l-seg.pt", HYP_L, 100, 30)}


def iou_matrix(gt: list[np.ndarray], pr: list[np.ndarray]) -> np.ndarray:
    m = np.zeros((len(gt), len(pr)), dtype=np.float32)
    for j, p in enumerate(pr):
        ps = p.sum()
        for i, g in enumerate(gt):
            inter = np.logical_and(g, p).sum()
            if inter:
                m[i, j] = inter / (g.sum() + ps - inter)
    return m


def score_field(rec: dict, conf: float) -> dict:
    """Hungarian match at IoU>=0.3 using only predictions with score>=conf."""
    keep = [j for j, s in enumerate(rec["scores"]) if s >= conf]
    n_gt = len(rec["gt"])
    out = {"tp": 0, "fp": len(keep), "fn": n_gt, "ious": [], "area": [], "maxd": [], "meand": []}
    if not keep or not n_gt:
        return out
    iou = np.asarray(rec["iou"], dtype=np.float32)[:, keep]
    ri, ci = linear_sum_assignment(-iou)
    for r, c in zip(ri, ci):
        if iou[r, c] >= MATCH_IOU:
            g, p = rec["gt"][r], rec["pred"][keep[c]]
            out["tp"] += 1
            out["ious"].append(float(iou[r, c]))
            if g["area"] > 0:
                out["area"].append(abs(p["area"] - g["area"]) / g["area"])
            if g["max_depth"] > 0:
                out["maxd"].append(abs(p["max_depth"] - g["max_depth"]) / g["max_depth"])
            if g["mean_depth"] > 0:
                out["meand"].append(abs(p["mean_depth"] - g["mean_depth"]) / g["mean_depth"])
    out["fp"] -= out["tp"]
    out["fn"] -= out["tp"]
    return out


def summarise(records: list[dict], conf: float) -> dict:
    tot = {"tp": 0, "fp": 0, "fn": 0, "ious": [], "area": [], "maxd": [], "meand": []}
    for r in records:
        s = score_field(r, conf)
        for k in tot:
            tot[k] += s[k]
    tp, fp, fn = tot["tp"], tot["fp"], tot["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    mean = lambda x: float(np.mean(x)) if x else None
    return {"conf": float(conf), "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc,
            "f1": 2 * p * rc / (p + rc) if p + rc else 0.0, "mean_iou": mean(tot["ious"]),
            "area_re": mean(tot["area"]), "max_depth_re": mean(tot["maxd"]), "mean_depth_re": mean(tot["meand"])}


def predict_fields(model: YOLO, names: list[str], label_dir: Path | None = None) -> tuple[list[dict], dict]:
    records, t_pre, t_inf, t_meas = [], 0.0, 0.0, 0.0
    for name in names:
        folder = DELIVERY / str(int(name.split("_")[0]))
        t0 = time.perf_counter()
        s = load_sample(folder)
        z, lab, px = s["z"], s["labels"], s["pixel_size"]
        if label_dir is not None:
            lab = np.load(label_dir / f"{name}.npy")
        bg = estimate_background(z, px)
        t1 = time.perf_counter()
        res = model.predict(source=str(ROOT / "data" / "images" / f"{name}.png"), conf=RAW_CONF, iou=0.5,
                            imgsz=1024, verbose=False, retina_masks=True)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        h, w = z.shape
        masks = masks_from_result(res, h, w)
        scores = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
        pred, pmasks, pscores = [], [], []
        for mi, m in enumerate(masks):
            meas = measure_instance(m, z, bg, px)
            if meas:
                pred.append({k: meas[k] for k in ("area", "max_depth", "mean_depth", "center")})
                pmasks.append(m)
                pscores.append(float(scores[mi]) if mi < len(scores) else 0.0)
        t3 = time.perf_counter()
        gt_ids = sorted(int(x) for x in np.unique(lab) if x > 0)
        gmasks = [lab == g for g in gt_ids]
        gt = [{k: measure_instance(g, z, bg, px)[k] for k in ("area", "max_depth", "mean_depth")} for g in gmasks]
        records.append({"field": name, "specimen": (int(name.split("_")[0]) - 1) // 4 + 1,
                        "tier": "highmag" if int(name.split("_")[0]) > 100 else "standard",
                        "scores": pscores, "pred": pred, "gt": gt,
                        "iou": iou_matrix(gmasks, pmasks).round(4).tolist()})
        t_pre += t1 - t0
        t_inf += t2 - t1
        t_meas += t3 - t2
    n = max(len(names), 1)
    timing = {"fields": len(names), "load_and_datum_s_per_field": t_pre / n,
              "yolo_inference_s_per_field": t_inf / n, "mask_measure_s_per_field": t_meas / n}
    return records, timing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["x", "l"], default="x")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--labels", choices=["rule", "final"], required=True,
                    help="rule = batch labels as delivered; final = batch labels after manual review corrections")
    args = ap.parse_args()
    pretrained, hyp, def_epochs, def_patience = ARCH[args.arch]
    args.epochs = args.epochs or def_epochs
    args.patience = args.patience or def_patience

    folds = json.loads((ROOT / "folds.json").read_text(encoding="utf-8"))["folds"]
    fold = folds[args.fold]
    name = f"fold{args.fold}_seed{args.seed}{args.tag}"
    lists = ROOT / ("lists_final" if args.labels == "final" else "lists")
    label_dir = ROOT / "labels_final" if args.labels == "final" else None
    suffix = "_final" if args.labels == "final" else ""
    suffix += "_l" if args.arch == "l" else ""
    out = ROOT / f"results{suffix}" / name
    project = ROOT / f"runs{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = YOLO(str(pretrained))
    model.train(data=str(lists / f"fold{args.fold}.yaml"), epochs=args.epochs, imgsz=1024, batch=2,
                device="0", project=str(project), name=name, exist_ok=True, workers=2,
                patience=args.patience, seed=args.seed, deterministic=True, plots=False, save=True,
                save_period=-1, **hyp)
    train_s = time.time() - t0
    best = project / name / "weights" / "best.pt"
    model = YOLO(str(best))

    inner, t_inner = predict_fields(model, fold["inner_val_fields"], label_dir)
    sweep_inner = [summarise(inner, c) for c in CONF_GRID]
    chosen = max(sweep_inner, key=lambda r: (round(r["f1"], 6), -abs(r["conf"] - 0.25)))["conf"]

    test, t_test = predict_fields(model, fold["test_fields"], label_dir)
    result = {
        "labels": args.labels, "arch": f"yolo11{args.arch}-seg",
        "fold": args.fold, "seed": args.seed, "epochs_max": args.epochs, "patience": args.patience,
        "test_specimens": fold["test_specimens"], "inner_val_specimens": fold["inner_val_specimens"],
        "conf_selected_on_inner_val": chosen,
        "test_at_selected_conf": summarise(test, chosen),
        "test_at_conf_0.25": summarise(test, 0.25),
        "test_by_tier_at_selected_conf": {
            t: summarise([r for r in test if r["tier"] == t], chosen) for t in ("standard", "highmag")},
        "test_by_specimen_at_selected_conf": {
            str(k): summarise([r for r in test if r["specimen"] == k], chosen) for k in fold["test_specimens"]},
        "inner_val_sweep": sweep_inner,
        "timing": {"train_s": train_s, "test": t_test, "inner_val": t_inner,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "peak_gpu_mem_GiB": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "ultralytics": __import__("ultralytics").__version__},
        "weights": str(best),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "raw_test.json").write_text(json.dumps(test), encoding="utf-8")
    (out / "raw_inner_val.json").write_text(json.dumps(inner), encoding="utf-8")
    s = result["test_at_selected_conf"]
    print(f"[{name}] conf={chosen} TP={s['tp']} FP={s['fp']} FN={s['fn']} "
          f"P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} train={train_s/60:.1f} min")


if __name__ == "__main__":
    main()
