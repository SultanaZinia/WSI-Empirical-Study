"""Gleason 4/5 regions of the PANDA test slides and their patch overlaps (evaluation only).

    python scripts/panda_regions.py --config configs/server_panda.yaml [--task-id I --n-tasks N]

Region rule (user decision 2026-11-27): union of mask values 4 and 5; parts whose closest edges are less than
lesion_merge_um (75 um, the operational threshold carried over from CAMELYON16) apart are one region,
transitively. Regions are found on mask level 1 (downsample 4). Patch overlaps count only the original level-0
Gleason 4/5 pixels; the gaps between merged parts do not count. Writes CACHE_ROOT/regions/<id>.npz with rows,
region_ids, fracs (every (patch, region) pair with overlap > 0, ordered by region then row, as /overlap),
diameter_um (max Feret), area_um2, has_g5, unassigned_px (level-0 Gleason 4/5 pixels outside every region),
merge_um, px_um and git_sha. Finished slides are skipped, so a rerun resumes.
"""
import argparse
import csv
import logging
import os
from pathlib import Path

import h5py
import numpy as np
import openslide

from lesionbench.config import git_sha, load_config
from lesionbench.preprocess.labels import merge_regions, region_shares, region_sizes_um

log = logging.getLogger("panda_regions")
LEVEL = 1


def slide_regions(mask: openslide.OpenSlide, coords: np.ndarray, ps: int, hi: np.ndarray, mpp0: float,
                  merge_um: float) -> dict:
    ds = int(round(mask.level_downsamples[LEVEL]))
    m1 = np.asarray(mask.read_region((0, 0), LEVEL, mask.level_dimensions[LEVEL]))[..., 0]
    g1, px_um = (m1 == 4) | (m1 == 5), mpp0 * ds
    lab, n = merge_regions(g1, merge_um, px_um)
    diam, area = region_sizes_um(lab, g1, n, px_um)
    rows, ids, fracs, unassigned = [], [], [], 0
    for i in np.flatnonzero(hi):  # patches with any level-0 Gleason 4/5 pixel (mask_fracs)
        x, y = map(int, coords[i])
        w = np.asarray(mask.read_region((x, y), 0, (ps, ps)))[..., 0]
        sh = region_shares((w == 4) | (w == 5), lab, x, y, ds, n)
        unassigned += int(round(sh[0] * ps * ps))
        for r in np.flatnonzero(sh[1:]):
            rows.append(i)
            ids.append(r)
            fracs.append(sh[r + 1])
    order = np.lexsort((rows, ids))
    return {"rows": np.asarray(rows, np.int64)[order], "region_ids": np.asarray(ids, np.int32)[order],
            "fracs": np.asarray(fracs, np.float32)[order], "diameter_um": diam, "area_um2": area,
            "has_g5": np.bincount(lab[m1 == 5], minlength=n + 1)[1:] > 0, "unassigned_px": unassigned,
            "merge_um": merge_um, "px_um": px_um}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    data, cache = Path(cfg["paths"]["data_root"]), Path(cfg["paths"]["cache_root"])
    merge_um = float(cfg["preprocess"]["lesion_merge_um"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(cfg["paths"]["slide_labels_csv"]) as fh:
        test = sorted(r["image_id"] for r in csv.DictReader(fh) if r["split"] == "test")
    ids, out, sha = test[args.task_id :: args.n_tasks], cache / "regions", git_sha()
    out.mkdir(exist_ok=True)
    log.info("task %d/%d: %d slides, merge %.0f um, git %s",
             args.task_id, args.n_tasks, len(ids), merge_um, sha)
    failed = []
    for sid in ids:
        dst = out / f"{sid}.npz"
        if dst.exists():
            continue
        try:
            with h5py.File(cache / "patches" / f"{sid}.h5") as f:
                coords, ps, mpp0 = f["coords"][:], int(f.attrs["patch_size_level0"]), float(f.attrs["mpp0"])
                hi = f["mask_fracs"][:, 4:6].sum(1) > 0
            res = slide_regions(openslide.OpenSlide(str(data / "masks" / f"{sid}_mask.tiff")), coords, ps, hi,
                                mpp0, merge_um)
            tmp = out / f"{sid}.tmp.npz"
            np.savez(tmp, **res, git_sha=sha)
            os.replace(tmp, dst)
            log.info("%s: %d regions, %d overlap pairs, %d unassigned px", sid, len(res["diameter_um"]),
                     len(res["rows"]), res["unassigned_px"])
        except Exception:
            log.exception("%s: failed", sid)
            failed.append(sid)
    if failed:
        log.error("failed slides: %s", failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
