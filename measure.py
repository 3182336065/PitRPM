"""Geometry measurement for corrosion pits from masks + height field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops


def estimate_background(z: np.ndarray, pixel_size_mm: float, close_um: float = 20.0, downsample: int = 4) -> np.ndarray:
    """Morphological ASF-style local surface baseline (closing on height)."""
    close_px = max(1, int(round((close_um * 1e-3) / pixel_size_mm)))
    if downsample > 1:
        z_ds = z[::downsample, ::downsample]
        r = max(1, close_px // downsample)
        struct = np.ones((2 * r + 1, 2 * r + 1), dtype=bool)
        bg_ds = ndi.grey_closing(z_ds, footprint=struct)
        yy = np.linspace(0, bg_ds.shape[0] - 1, z.shape[0])
        xx = np.linspace(0, bg_ds.shape[1] - 1, z.shape[1])
        yi, xi = np.meshgrid(yy, xx, indexing="ij")
        bg = ndi.map_coordinates(bg_ds, [yi, xi], order=1, mode="nearest")
    else:
        struct = np.ones((2 * close_px + 1, 2 * close_px + 1), dtype=bool)
        bg = ndi.grey_closing(z, footprint=struct)
    return bg.astype(np.float32)


def mask_to_polygon_norm(mask: np.ndarray) -> list[float] | None:
    """Convert binary mask to YOLO-normalized polygon (even-length xy list)."""
    import cv2

    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 3:
        return None
    eps = 0.002 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, max(eps, 0.5), True)
    if len(approx) < 3:
        approx = cnt
    h, w = mask.shape
    poly = []
    for p in approx.reshape(-1, 2):
        poly.extend([float(p[0]) / w, float(p[1]) / h])
    return poly if len(poly) >= 6 else None


def measure_instance(
    mask: np.ndarray,
    z: np.ndarray,
    bg: np.ndarray,
    pixel_size_mm: float,
) -> dict:
    """Compute area / depth metrics for one instance mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return {}
    depth = (bg - z) * mask
    depth_vals = depth[mask]
    depth_vals = depth_vals[np.isfinite(depth_vals)]
    if depth_vals.size == 0:
        return {}

    area = float(mask.sum() * pixel_size_mm * pixel_size_mm)
    max_depth = float(depth_vals.max())
    mean_depth = float(depth_vals.mean())
    # pit volume = depth residual integrated over the mask (mm^3)
    volume = float(depth_vals.sum() * pixel_size_mm * pixel_size_mm)
    cx = float(xs.mean() * pixel_size_mm)
    cy = float(ys.mean() * pixel_size_mm)

    # equivalent ellipse via regionprops
    lab = label(mask.astype(np.uint8))
    props = regionprops(lab)
    if props:
        p0 = max(props, key=lambda p: p.area)
        # major/minor axis length in pixels -> mm
        length = float(p0.axis_major_length * pixel_size_mm)
        width = float(p0.axis_minor_length * pixel_size_mm)
        minr, minc, maxr, maxc = p0.bbox
        bbox_width = float((maxc - minc) * pixel_size_mm)
        bbox_height = float((maxr - minr) * pixel_size_mm)
    else:
        length = width = bbox_width = bbox_height = 0.0
        minr = int(ys.min())
        maxr = int(ys.max()) + 1
        minc = int(xs.min())
        maxc = int(xs.max()) + 1

    z_min = float(z[mask].min())
    z_max = float(z[mask].max())
    return {
        "class_name": "corrosion_pit",
        "center": [cx, cy],
        "area": area,
        "volume": volume,
        "length": length,
        "width": width,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "max_depth": max_depth,
        "mean_depth": mean_depth,
        "num_points": int(mask.sum()),
        "bbox_3d": {
            "min": [float(minc * pixel_size_mm), float(minr * pixel_size_mm), z_min],
            "max": [float(maxc * pixel_size_mm), float(maxr * pixel_size_mm), z_max],
        },
    }


def refine_mask_with_depth(
    mask: np.ndarray,
    z: np.ndarray,
    bg: np.ndarray,
    expand_px: int = 8,
    min_depth_mm: float = 0.0004,
) -> np.ndarray:
    """Refine YOLO mask using local depth residual inside an expanded bbox."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask
    h, w = mask.shape
    y0 = max(0, int(ys.min()) - expand_px)
    y1 = min(h, int(ys.max()) + expand_px + 1)
    x0 = max(0, int(xs.min()) - expand_px)
    x1 = min(w, int(xs.max()) + expand_px + 1)
    depth = bg - z
    roi = depth[y0:y1, x0:x1]
    seed = mask[y0:y1, x0:x1]
    thr = max(min_depth_mm, float(np.median(depth[mask])) * 0.35)
    cand = roi >= thr
    # keep components overlapping the seed
    lab, n = ndi.label(cand)
    keep = np.zeros_like(cand, dtype=bool)
    for i in range(1, n + 1):
        comp = lab == i
        if np.logical_and(comp, seed).any():
            keep |= comp
    if not keep.any():
        return mask
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = keep
    # fill small holes
    out = ndi.binary_fill_holes(out)
    return out


def instances_from_label_map(
    labels: np.ndarray,
    z: np.ndarray,
    pixel_size_mm: float,
    close_um: float = 20.0,
) -> list[dict]:
    """Measure all instances from an integer label map."""
    h, w = labels.shape
    assert z.shape == (h, w)
    bg = estimate_background(z, pixel_size_mm, close_um=close_um)
    out = []
    for iid in sorted(int(x) for x in np.unique(labels) if x > 0):
        mask = labels == iid
        m = measure_instance(mask, z, bg, pixel_size_mm)
        if m:
            m["instance_id"] = iid
            out.append(m)
    return out
