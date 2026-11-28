"""PANDA region hits and slide AUC from finished runs (test set, Gleason 4/5 regions).

    python scripts/panda_retention.py --config configs/server_panda.yaml --backbone uni

Same hit rule as CAMELYON (``aggregate.lesion_hits``): a region is eligible (``hittable``) if a patch overlaps
it by >= the primary threshold, and hit if a kept patch does. Kept patches come from each run's retained.npz,
so the hits do not depend on the patch labels the run used. Regions and overlaps: CACHE_ROOT/regions/<id>.npz
(scripts/panda_regions.py). Region ceiling (``oracle_region``): OracleLSRSelector on the region overlaps
(region round-robin, random region order, seed crc32(slide_id) XOR config seed); it does not depend on the
fold and is written once, as fold 0. Writes OUTPUT_ROOT/analysis/<backbone>/panda_region_hits.csv,
panda_slide_auc.csv and panda_retention.json (provenance).
"""
import argparse
import csv
import zlib
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from lesionbench.config import load_config, write_run_json
from lesionbench.eval.aggregate import lesion_hits, run_dirs, slide_auc, write_csv
from lesionbench.preprocess.annotations import size_class
from lesionbench.selectors.controls import OracleLSRSelector

BINS = {"itc": "le0.2mm", "micro": "0.2-2mm", "macro": "gt2mm"}  # study-defined Feret diameter bins
EMPTY = (np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0))


def ceiling_hits(n: int, K: int, rows, ids, fracs, n_regions: int, t: float, seed: int) -> np.ndarray:
    """(n_regions,) 0/1: regions hit by the region round-robin oracle at budget K."""
    res = OracleLSRSelector().select(torch.empty(n, 0), K, overlap_rows=rows, overlap_lesions=ids,
                                     overlap_fracs=fracs, threshold=t, seed=seed)
    ok = np.isin(rows, res.retained_idx.numpy()) & (fracs >= t)
    return np.isin(np.arange(n_regions), ids[ok]).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backbone", default="uni")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cache, t, ts = Path(cfg["paths"]["cache_root"]), cfg["primary_overlap_threshold"], \
        cfg["strict_overlap_threshold"]
    with open(cfg["paths"]["slide_labels_csv"]) as fh:
        test = sorted(r["image_id"] for r in csv.DictReader(fh) if r["split"] == "test")
    overlaps = defaultdict(lambda: EMPTY)  # val slides have no region file: lesion_hits skips them
    for sid in test:
        z = np.load(cache / "regions" / f"{sid}.npz")
        overlaps[sid] = (z["rows"], z["region_ids"], z["fracs"], z["diameter_um"])

    runs = run_dirs(Path(cfg["paths"]["output_root"]) / "runs" / args.backbone)
    st = cfg["strata_mm"]
    hits = [h for h in lesion_hits(runs, overlaps, t, ts, [], st) if h["split"] == "test"]
    for sid in test:
        rows, ids, fracs, diam = overlaps[sid]
        if len(diam) == 0:
            continue
        with h5py.File(cache / "patches" / f"{sid}.h5") as f:
            n = len(f["coords"])
        seed = zlib.crc32(sid.encode()) ^ int(cfg["seed"])
        hittable = np.isin(np.arange(len(diam)), ids[fracs >= t])
        for K in cfg["budgets"]:
            hit = ceiling_hits(n, K, rows, ids, fracs, len(diam), t, seed)
            assert hit.sum() >= min(K, hittable.sum()) and not (hit & ~hittable).any(), (sid, K)
            for r, d in enumerate(diam):
                hits.append({"method": "oracle_region", "K": str(K), "fold": 0, "split": "test",
                             "slide_id": sid, "lesion_id": r, "diameter_um": float(d),
                             "size_class": size_class(d / 1000, st["itc_max"], st["micro_max"]),
                             "exhaustive": 1, "hittable": int(hittable[r]), "hit": int(hit[r]),
                             "hit_strict": ""})
    for h in hits:
        h["size_class"], h["region_id"] = BINS[h["size_class"]], h.pop("lesion_id")
        h.pop("exhaustive")
    out = Path(cfg["paths"]["output_root"]) / "analysis" / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "panda_region_hits.csv", hits)
    write_csv(out / "panda_slide_auc.csv", [a for a in slide_auc(runs) if a["split"] == "test"])
    write_run_json(out, cfg, "panda_retention.json", backbone=args.backbone,
                   runs=[f"{m}/fold{f}/K{K}" for m, K, f, _ in runs])
    print(out / "panda_region_hits.csv", len(hits), "rows")


if __name__ == "__main__":
    main()
