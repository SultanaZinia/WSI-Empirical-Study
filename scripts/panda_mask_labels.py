"""Add PANDA label-mask classes to the patch files, before feature extraction (which copies patch_labels).

    python scripts/panda_mask_labels.py --config configs/server_panda.yaml [--task-id I --n-tasks N]

For CACHE_ROOT/patches/<id>.h5 with a mask DATA_ROOT/masks/<id>_mask.tiff, writes /mask_fracs (N, 6): the
share of each Radboud mask value in each patch (0 background, 1 stroma, 2 benign epithelium, 3/4/5 Gleason
3/4/5), and sets /patch_labels = cancer share (values 3-5) >= primary_overlap_threshold, the CAMELYON rule.
lesion_ids stay -1 (no region rule yet). Slides without a mask get attr has_mask = 0 and keep all-zero labels.
Files are rewritten atomically; a file with the attr has_mask already set is skipped, so a rerun resumes.
"""
import argparse
import logging
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import openslide

from lesionbench.config import git_sha, load_config
from lesionbench.preprocess.labels import class_fractions

log = logging.getLogger("panda_mask_labels")
N_CLASSES, CANCER = 6, slice(3, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    data, cache = Path(cfg["paths"]["data_root"]), Path(cfg["paths"]["cache_root"])
    thr = cfg["primary_overlap_threshold"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    files = sorted((cache / "patches").glob("*.h5"))[args.task_id :: args.n_tasks]
    sha = git_sha()
    log.info("task %d/%d: %d slides, threshold %.2f, git %s",
             args.task_id, args.n_tasks, len(files), thr, sha)
    failed = []
    for pf in files:
        with h5py.File(pf) as f:
            if "has_mask" in f.attrs:
                continue
            coords, ps = f["coords"][:], int(f.attrs["patch_size_level0"])
        mask_path = data / "masks" / f"{pf.stem}_mask.tiff"
        tmp = pf.with_name(pf.name + ".tmp")
        try:
            shutil.copyfile(pf, tmp)
            with h5py.File(tmp, "r+") as f:
                f.attrs.update({"has_mask": int(mask_path.exists()), "mask_label_git_sha": sha})
                if mask_path.exists():
                    mask = openslide.OpenSlide(str(mask_path))
                    image = openslide.OpenSlide(str(data / "images" / f"{pf.stem}.tif"))
                    if mask.dimensions != image.dimensions:
                        raise ValueError(f"mask {mask.dimensions} != image {image.dimensions}")
                    # Radboud masks store the label in the red channel
                    fr = np.stack([class_fractions(
                        np.asarray(mask.read_region((int(x), int(y)), 0, (ps, ps)))[..., 0], N_CLASSES)
                        for x, y in coords])
                    f.create_dataset("mask_fracs", data=fr)
                    f["patch_labels"][:] = (fr[:, CANCER].sum(1) >= thr).astype(np.uint8)
                    f.attrs["patch_label_rule"] = f"mask values 3-5 share >= {thr}"
                    log.info("%s: %d patches, %d cancer",
                             pf.stem, len(coords), int(f["patch_labels"][:].sum()))
            os.replace(tmp, pf)
        except Exception:
            log.exception("%s: failed", pf.stem)
            tmp.unlink(missing_ok=True)
            failed.append(pf.stem)
    if failed:
        log.error("failed slides: %s", failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
