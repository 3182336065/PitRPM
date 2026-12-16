"""Specimen-grouped outer/inner folds for the revision (Reviewer 2, points 1-2).

Specimen k owns delivery folders 4k-3 .. 4k (four fields per specimen, numbered
consecutively). Specimens 26-30 hold all high-magnification fields (101-120).

Outer CV: 5 folds, each = 5 standard + 1 high-mag specimen. Standard specimens
are assigned greedily by pit count so folds carry similar reference populations.
Inner split (per outer fold): 3 standard + 1 high-mag training specimens are
held out for checkpoint selection, early stopping and confidence selection.
The outer test fold is never used for any of those decisions.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"D:\Desktop\paper\pit_detect - 副本\delivery\manifest.csv")
N_FOLDS = 5
SEED = 2026


def main() -> None:
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    fields = {}
    for r in rows:
        folder = int(r["folder"])
        name = f"{folder:03d}_{r['csv']}"
        fields[name] = {
            "folder": folder,
            "specimen": (folder - 1) // 4 + 1,
            "tier": "highmag" if folder > 100 else "standard",
            "acq_date": r["date"],
            "num_pits": int(r["num_pits"]),
        }
    assert len(fields) == 120

    spec = {}
    for name, f in fields.items():
        s = spec.setdefault(f["specimen"], {"fields": [], "pits": 0, "tier": f["tier"], "dates": set()})
        s["fields"].append(name)
        s["pits"] += f["num_pits"]
        s["dates"].add(f["acq_date"])
    assert len(spec) == 30 and all(len(s["fields"]) == 4 for s in spec.values())
    assert {s["tier"] for k, s in spec.items() if k <= 25} == {"standard"}
    assert {s["tier"] for k, s in spec.items() if k > 25} == {"highmag"}

    rng = random.Random(SEED)
    std = sorted((k for k in spec if k <= 25), key=lambda k: (-spec[k]["pits"], k))
    folds = [[] for _ in range(N_FOLDS)]
    load = [0] * N_FOLDS
    for k in std:
        open_f = [i for i in range(N_FOLDS) if len(folds[i]) < 5]
        i = min(open_f, key=lambda i: (load[i], rng.random()))
        folds[i].append(k)
        load[i] += spec[k]["pits"]
    hi = [k for k in spec if k > 25]
    rng.shuffle(hi)
    for i, k in enumerate(hi):
        folds[i].append(k)
        load[i] += spec[k]["pits"]

    out = {"seed": SEED, "rule": __doc__.strip(), "specimens": {}, "folds": []}
    for k, s in sorted(spec.items()):
        out["specimens"][k] = {"fields": sorted(s["fields"]), "pits": s["pits"], "tier": s["tier"],
                               "acq_dates": sorted(s["dates"])}
    for i, test_specs in enumerate(folds):
        train_specs = [k for k in sorted(spec) if k not in test_specs]
        tr_std = [k for k in train_specs if k <= 25]
        tr_hi = [k for k in train_specs if k > 25]
        r = random.Random(SEED * 100 + i)
        inner = sorted(r.sample(tr_std, 3) + r.sample(tr_hi, 1))
        fit = [k for k in train_specs if k not in inner]
        f_names = lambda ks: sorted(n for k in ks for n in spec[k]["fields"])
        out["folds"].append({
            "fold": i,
            "test_specimens": sorted(test_specs),
            "inner_val_specimens": inner,
            "fit_specimens": fit,
            "test_fields": f_names(test_specs),
            "inner_val_fields": f_names(inner),
            "fit_fields": f_names(fit),
            "test_pits": sum(spec[k]["pits"] for k in test_specs),
            "inner_val_pits": sum(spec[k]["pits"] for k in inner),
            "fit_pits": sum(spec[k]["pits"] for k in fit),
        })
        assert not set(test_specs) & set(train_specs)
        assert not set(inner) & set(fit)

    all_test = sorted(k for f in out["folds"] for k in f["test_specimens"])
    assert all_test == sorted(spec)
    (ROOT / "folds.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    lists = ROOT / "lists"
    lists.mkdir(exist_ok=True)
    img = ROOT / "data" / "images"
    for f in out["folds"]:
        for part in ("fit", "inner_val", "test"):
            (lists / f"fold{f['fold']}_{part}.txt").write_text(
                "\n".join(str(img / f"{n}.png") for n in f[f"{part}_fields"]) + "\n", encoding="utf-8")
        (lists / f"fold{f['fold']}.yaml").write_text(
            f"path: {ROOT.as_posix()}\n"
            f"train: {(lists / f'fold{f['fold']}_fit.txt').as_posix()}\n"
            f"val: {(lists / f'fold{f['fold']}_inner_val.txt').as_posix()}\n"
            "nc: 1\nnames:\n  0: corrosion_pit\n", encoding="utf-8")
        print(f"fold {f['fold']}: test {f['test_specimens']} ({f['test_pits']} pits) | "
              f"inner {f['inner_val_specimens']} ({f['inner_val_pits']}) | fit {len(f['fit_specimens'])} specs ({f['fit_pits']})")
    multi = {k: s["acq_dates"] for k, s in out["specimens"].items() if len(s["acq_dates"]) > 1}
    print("specimens spanning acquisition dates:", multi)


if __name__ == "__main__":
    main()
