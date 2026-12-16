"""Predict pits + measure area/depth; evaluate against GT."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Windows OpenMP fix (same as train.py): torch + numpy ship different libiomp5md.dll
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from ultralytics import YOLO

from measure import estimate_background, measure_instance


def maybe_refine(mask, z, bg, enable: bool):
    if not enable:
        return mask
    from measure import refine_mask_with_depth
    return refine_mask_with_depth(mask, z, bg)


ROOT = Path(__file__).resolve().parent


def masks_from_result(result, h: int, w: int) -> list[np.ndarray]:
    if result.masks is None:
        return []
    masks = result.masks.data.cpu().numpy()  # [n, mh, mw]
    out = []
    for m in masks:
        m_bin = (cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5)
        out.append(m_bin)
    return out


def match_instances(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray], iou_thr: float = 0.3):
    if not gt_masks or not pred_masks:
        return [], list(range(len(gt_masks))), list(range(len(pred_masks)))
    iou = np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)
    for i, g in enumerate(gt_masks):
        gsum = g.sum()
        for j, p in enumerate(pred_masks):
            inter = np.logical_and(g, p).sum()
            union = gsum + p.sum() - inter
            iou[i, j] = inter / union if union > 0 else 0.0
    ri, ci = linear_sum_assignment(-iou)
    pairs, used_g, used_p = [], set(), set()
    for r, c in zip(ri, ci):
        if iou[r, c] >= iou_thr:
            pairs.append((int(r), int(c), float(iou[r, c])))
            used_g.add(int(r))
            used_p.add(int(c))
    miss = [i for i in range(len(gt_masks)) if i not in used_g]
    fp = [j for j in range(len(pred_masks)) if j not in used_p]
    return pairs, miss, fp


def visualize(img_bgr: np.ndarray, preds: list[dict], out_path: Path) -> None:
    vis = img_bgr.copy()
    for i, p in enumerate(preds, 1):
        mask = p["_mask"]
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        color = (0, 0, 255)
        contour = np.zeros(mask.shape, dtype=np.uint8)
        contour[mask] = 255
        cnts, _ = cv2.findContours(contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 1)
        cx, cy = int(xs.mean()), int(ys.mean())
        label = f"{i}:A={p['area']*1e6:.1f}um2 D={p['max_depth']*1e3:.2f}um"
        cv2.putText(vis, label, (max(0, cx - 40), max(12, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", vis)
    if ok:
        buf.tofile(str(out_path))
    else:
        print(f"[warn] imencode failed: {out_path}")


def run_split(
    model: YOLO,
    split: str,
    dataset: Path,
    conf: float,
    iou: float,
    imgsz: int,
    out_dir: Path,
    refine: bool = False,
) -> dict:
    cache_dir = dataset / "cache" / split
    img_dir = dataset / "images" / split
    files = sorted(cache_dir.glob("*.npz"))
    stats = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "ious": [],
        "area_rel": [],
        "max_depth_rel": [],
        "mean_depth_rel": [],
        "per_image": [],
    }
    pred_root = out_dir / "predictions" / split
    vis_root = out_dir / "viz" / split
    pred_root.mkdir(parents=True, exist_ok=True)
    vis_root.mkdir(parents=True, exist_ok=True)

    for f in tqdm(files, desc=f"eval-{split}"):
        data = np.load(f)
        z = data["z"].astype(np.float32)
        gt_lab = data["labels"].astype(np.int32)
        pixel_size = float(data["pixel_size"][0])
        name = f.stem
        img_path = img_dir / f"{name}.png"
        img = cv2.imread(str(img_path))
        h, w = z.shape

        result = model.predict(
            source=str(img_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
            retina_masks=True,
        )[0]
        pred_masks = masks_from_result(result, h, w)
        scores = []
        if result.boxes is not None and len(result.boxes):
            scores = result.boxes.conf.cpu().numpy().tolist()
        while len(scores) < len(pred_masks):
            scores.append(0.0)

        bg = estimate_background(z, pixel_size)
        preds = []
        for mi, mask in enumerate(pred_masks):
            mask = maybe_refine(mask, z, bg, refine)
            m = measure_instance(mask, z, bg, pixel_size)
            if not m:
                continue
            m["score"] = float(scores[mi]) if mi < len(scores) else 0.0
            m["instance_id"] = mi + 1
            m["_mask"] = mask
            preds.append(m)

        gt_ids = sorted(int(x) for x in np.unique(gt_lab) if x > 0)
        gt_masks = [gt_lab == gid for gid in gt_ids]
        pairs, miss, fp = match_instances(gt_masks, [p["_mask"] for p in preds])

        for gi, pi, ov in pairs:
            stats["tp"] += 1
            stats["ious"].append(ov)
            g = measure_instance(gt_masks[gi], z, bg, pixel_size)
            p = preds[pi]
            if g["area"] > 0:
                stats["area_rel"].append(abs(p["area"] - g["area"]) / g["area"])
            if g["max_depth"] > 0:
                stats["max_depth_rel"].append(abs(p["max_depth"] - g["max_depth"]) / g["max_depth"])
            if g["mean_depth"] > 0:
                stats["mean_depth_rel"].append(abs(p["mean_depth"] - g["mean_depth"]) / g["mean_depth"])
        stats["fn"] += len(miss)
        stats["fp"] += len(fp)

        # serialize without masks
        serial = []
        for p in preds:
            q = {k: v for k, v in p.items() if k != "_mask"}
            serial.append(q)
        with open(pred_root / f"{name}.json", "w", encoding="utf-8") as jf:
            json.dump(
                {
                    "image": name,
                    "pixel_size_mm": pixel_size,
                    "num_pits": len(serial),
                    "instances": serial,
                    "match": {"tp": len(pairs), "fn": len(miss), "fp": len(fp)},
                },
                jf,
                indent=2,
            )
        visualize(img, preds, vis_root / f"{name}.png")
        stats["per_image"].append(
            {"image": name, "gt": len(gt_ids), "pred": len(preds), "tp": len(pairs), "fn": len(miss), "fp": len(fp)}
        )

    def _mean(xs):
        return float(np.mean(xs)) if xs else None

    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    summary = {
        "split": split,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_iou": _mean(stats["ious"]),
        "mean_area_rel_err": _mean(stats["area_rel"]),
        "mean_max_depth_rel_err": _mean(stats["max_depth_rel"]),
        "mean_mean_depth_rel_err": _mean(stats["mean_depth_rel"]),
        "n_images": len(files),
    }
    return summary


def predict_one(model: YOLO, folder: Path, conf: float, iou: float, imgsz: int, out_dir: Path, refine: bool = False) -> dict:
    from prepare_dataset import build_multimodal_image, load_sample

    s = load_sample(folder)
    if s is None:
        raise FileNotFoundError(folder)
    img = build_multimodal_image(s["z"], s["pixel_size"])
    tmp = out_dir / "_tmp_infer.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(str(tmp))
    else:
        raise RuntimeError(f"imencode failed for {tmp}")
    result = model.predict(source=str(tmp), conf=conf, iou=iou, imgsz=imgsz, verbose=False, retina_masks=True)[0]
    h, w = s["z"].shape
    pred_masks = masks_from_result(result, h, w)
    bg = estimate_background(s["z"], s["pixel_size"])
    preds = []
    for mi, mask in enumerate(pred_masks):
        mask = maybe_refine(mask, s["z"], bg, refine)
        m = measure_instance(mask, s["z"], bg, s["pixel_size"])
        if m:
            m["instance_id"] = mi + 1
            m["_mask"] = mask
            preds.append(m)
    name = f"{s['folder_id']:03d}_{s['stem']}"
    visualize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), preds, out_dir / f"{name}_pred.png")
    serial = [{k: v for k, v in p.items() if k != "_mask"} for p in preds]
    payload = {"image": name, "num_pits": len(serial), "unit": "mm", "instances": serial}
    with open(out_dir / f"{name}_pred.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "runs" / "pit_yolo11l_seg" / "weights" / "best.pt")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "both"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--folder", type=Path, default=None, help="optional single delivery folder to predict")
    ap.add_argument("--refine", action="store_true", help="optional depth-based mask refinement")
    args = ap.parse_args()

    model = YOLO(str(args.weights))
    if args.folder:
        payload = predict_one(model, args.folder, args.conf, args.iou, args.imgsz, args.out / "single", refine=args.refine)
        print(json.dumps({"num_pits": payload["num_pits"], "areas": [x["area"] for x in payload["instances"]]}, indent=2))
        return

    summaries = []
    splits = ["train", "val"] if args.split == "both" else [args.split]
    for sp in splits:
        summary = run_split(model, sp, args.dataset, args.conf, args.iou, args.imgsz, args.out, refine=args.refine)
        summaries.append(summary)
        print(json.dumps(summary, indent=2))
    with open(args.out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)


if __name__ == "__main__":
    main()
