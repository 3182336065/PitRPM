"""Prepare multimodal YOLO-seg dataset from delivery annotations."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from measure import estimate_background, mask_to_polygon_norm


ROOT = Path(__file__).resolve().parent
DELIVERY = ROOT.parent / "delivery"


def load_sample(folder: Path) -> dict | None:
    npy_points = list(folder.glob("*_points.npy"))
    if not npy_points:
        return None
    stem = npy_points[0].name.replace("_points.npy", "")
    points = np.load(folder / f"{stem}_points.npy")
    labels = np.load(folder / f"{stem}_labels.npy")
    with open(folder / f"{stem}_instances.json", encoding="utf-8") as f:
        meta = json.load(f)
    grid = meta["grid"]
    h, w = int(grid[0]), int(grid[1])
    z = points[:, 2].reshape(h, w).astype(np.float32)
    lab = labels.reshape(h, w).astype(np.int32)
    pixel_size = float(meta["pixel_size"])
    return {
        "folder_id": int(folder.name),
        "stem": stem,
        "z": z,
        "labels": lab,
        "pixel_size": pixel_size,
        "params_profile": meta.get("params_profile", "default_0.25um"),
        "num_instances": int(meta.get("num_instances", lab.max())),
    }


def build_multimodal_image(z: np.ndarray, pixel_size: float) -> np.ndarray:
    """
    Build 3-channel multimodal tensor (uint8 RGB-like):
      R: percentile-normalized height
      G: depth residual vs morphological baseline (pit signal)
      B: local gradient magnitude (edge / texture)
    """
    zf = z.astype(np.float32)
    finite = np.isfinite(zf)
    if not finite.any():
        return np.zeros((*z.shape, 3), dtype=np.uint8)
    fill = float(np.nanmedian(zf[finite]))
    zf = np.where(finite, zf, fill)

    lo, hi = np.percentile(zf, [1, 99])
    height = np.clip((zf - lo) / max(hi - lo, 1e-12), 0, 1)

    bg = estimate_background(zf, pixel_size, close_um=20.0, downsample=4)
    depth = np.clip(bg - zf, 0, None)
    dhi = np.percentile(depth, 99.5) if depth.max() > 0 else 1.0
    depth_n = np.clip(depth / max(float(dhi), 1e-12), 0, 1)

    gx = cv2.Sobel(zf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(zf, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    ghi = np.percentile(grad, 99)
    grad_n = np.clip(grad / max(float(ghi), 1e-12), 0, 1)

    rgb = np.stack([height, depth_n, grad_n], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def write_yolo_label(path: Path, labels: np.ndarray) -> int:
    h, w = labels.shape
    lines = []
    for iid in sorted(int(x) for x in np.unique(labels) if x > 0):
        poly = mask_to_polygon_norm(labels == iid)
        if poly is None:
            continue
        lines.append("0 " + " ".join(f"{v:.6f}" for v in poly))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def prepare(out_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> None:
    folders = sorted(
        [p for p in DELIVERY.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    samples = []
    for folder in tqdm(folders, desc="scan"):
        s = load_sample(folder)
        if s is not None:
            samples.append(s)
    assert samples, "no samples found"

    # stratified-ish split: keep highmag together proportionally
    rng = random.Random(seed)
    by_prof: dict[str, list] = {}
    for s in samples:
        by_prof.setdefault(s["params_profile"], []).append(s)
    train, val = [], []
    for _, group in by_prof.items():
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_ratio)))
        val.extend(group[:n_val])
        train.extend(group[n_val:])

    for split, items in [("train", train), ("val", val)]:
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for s in tqdm(items, desc=f"write-{split}"):
            name = f"{s['folder_id']:03d}_{s['stem']}"
            img = build_multimodal_image(s["z"], s["pixel_size"])
            # also keep a copy of pseudo-color height for human view is optional
            # NOTE: cv2.imwrite fails silently on non-ASCII paths (Windows) -> use imencode+tofile
            ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError(f"imencode failed for {name}")
            buf.tofile(str(img_dir / f"{name}.png"))
            n = write_yolo_label(lbl_dir / f"{name}.txt", s["labels"])
            # cache z/labels for measurement eval
            cache = out_dir / "cache" / split
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache / f"{name}.npz",
                z=s["z"],
                labels=s["labels"],
                pixel_size=np.array([s["pixel_size"]], dtype=np.float64),
                folder_id=np.array([s["folder_id"]], dtype=np.int32),
                num_gt=np.array([s["num_instances"]], dtype=np.int32),
            )
            if n != s["num_instances"]:
                print(f"warn {name}: polygons={n} gt={s['num_instances']}")

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "corrosion_pit"},
        "nc": 1,
    }
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=True)

    split_meta = {
        "train": [f"{s['folder_id']:03d}_{s['stem']}" for s in train],
        "val": [f"{s['folder_id']:03d}_{s['stem']}" for s in val],
        "n_train": len(train),
        "n_val": len(val),
        "seed": seed,
    }
    with open(out_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)
    print(f"done: train={len(train)} val={len(val)} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dataset")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    prepare(args.out, val_ratio=args.val_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
