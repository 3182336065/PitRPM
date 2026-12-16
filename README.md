# PitRPM: instance-resolved measurement of corrosion pits from confocal topography

Code, a runnable data subset and trained weights accompanying the manuscript

> *Instance resolved measurement of corrosion pits in an aluminium lithium alloy using confocal topography*

## What this repository contains

| Path | Content |
|---|---|
| `demo.py` | End-to-end run: builds the three-channel input, segments instances, measures area and depth on the original height field, matches to reference masks and prints metrics |
| `measure.py` | Local surface datum (morphological closing, 20 µm) and instance geometry (projected area, maximum and mean depth) |
| `prepare_dataset.py` | Three-channel representation: normalised height, non-negative depth residual, Sobel gradient |
| `predict.py` | Evaluation helpers (Hungarian mask matching at IoU ≥ 0.3, per-instance relative errors) |
| `train_v2.py` | YOLO11x-seg training with the hyperparameters used in the paper |
| `cv_run.py` | Specimen-grouped five-fold cross-validation (train/inner-validation/outer-test) |
| `make_folds.py` | Fold construction from field numbering (four consecutive fields per specimen) |
| `data/` | Six 1024 × 1024 height fields with reviewed instance masks — the complete test fields of outer fold 2 for three specimens |
| `data/index.json` | Per-field metadata and reference instance measurements (area, maximum and mean depth, µm) |

## Quick start

```bash
pip install -r requirements.txt
python demo.py --weights weights/yolo11x_seg_fold2.pt
```

The trained model (`yolo11x_seg_fold2.pt`, 119 MB) is attached to
[release v1.0](https://github.com/3182336065/PitRPM/releases/tag/v1.0) because it
exceeds the 100 MB file limit. Download it and place it in `weights/` before
running the demo.

Expected output on the bundled fields (YOLO11x-seg, confidence 0.25):

```
pooled
  precision 0.818  recall 0.857  F1 0.837
  matched-mask mIoU 0.754
  area RE 0.288  max-depth RE 0.0104  mean-depth RE 0.056
```

The six fields are the outer-test fields of fold 2, so the bundled fold-2 weights
have not seen them during training or model selection.

## Data format

Each `data/<field>.npz` holds

| Array | Type | Meaning |
|---|---|---|
| `z` | float32, 1024 × 1024 | height in **mm** (LEXT export; 1 mm = 1000 µm) |
| `labels` | uint16, 1024 × 1024 | instance map, 0 = background, k = pit k |
| `pixel_size_um` | float32 | lateral sampling (0.25 µm for all fields here) |
| `specimen` | int16 | specimen identifier |

Depth is the residual relative to a morphological local datum (`bg - z`), in mm,
not an absolute depth measured from the original surface to the pit bottom.

## Reference annotations

Reference instance masks were generated automatically by a rule-based
segmentation of the depth residual and then checked manually. The review
re-delineated boundaries that did not follow the pit margin and removed
instances that did not meet the pit definition; the interface also allowed
missed pits to be added.

## Reproducing the grouped cross-validation

`cv_run.py` expects the full 120-field set arranged as `data_final/images/*.png`
and `labels_final/*.npy`, with fold lists from `make_folds.py`. The complete
dataset, all fold assignments and the ten trained models are attached to
[release v1.1-data](https://github.com/3182336065/PitRPM/releases/tag/v1.1-data):
`PitRPM_full_dataset_v1.zip` (120 height fields with both label versions, fold
lists and inner-validation lists) and the YOLO11x-seg and YOLO11l-seg
checkpoints for every fold and seed. The YOLO11x archive is split into three
byte-exact parts to keep each upload under 400 MB; reassemble them as described
in `README_JOIN_weights_yolo11x.txt` and check the result against the `.sha256`
files. This repository is sized so that the algorithm can be run and inspected
without that download.

## Requirements

Python ≥ 3.10, PyTorch (CUDA optional), Ultralytics ≥ 8.4, NumPy, OpenCV,
SciPy, scikit-image. Tested with Python 3.12, torch 2.13.0+cu132 and
ultralytics 8.4.135 on an NVIDIA RTX 5070 Ti.

## Licence

Code: MIT (`LICENSE`). Data and annotations: CC BY 4.0 (`DATA_LICENSE.md`).

## Contact

Corresponding author: Dejun Liu (liudjwxx801@yeah.net), Rocket Force University
of Engineering.
