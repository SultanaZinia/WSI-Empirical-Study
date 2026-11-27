"""Slides for training and evaluation: features + patch grid (model inputs) kept apart from evaluation-only
annotations (patch labels, lesion ids, lesion overlaps), which never enter a bag."""

import csv
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

from ..metrics.probe import max_overlap
from ..selectors.slicechat import grid_from_coords


@dataclass
class Slide:
    slide_id: str
    split: str  # "train" (official training set) or "test"
    label: int  # official slide label: training from the file name (tumor_/normal_), test from annotations
    features: Tensor  # (N, D) float32
    grid: Tensor  # (N, 2) long, patch grid from level-0 coords
    stratum: str
    n_lesions: int
    patch_labels: np.ndarray = field(repr=False)  # evaluation only (at the primary threshold if given)
    lesion_ids: np.ndarray = field(repr=False)  # evaluation only
    overlap: tuple = field(repr=False)  # (rows, lesion ids, fracs), evaluation only
    lesion_diameter_um: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)  # evaluation only
    groups: Tensor | None = field(default=None, repr=False)  # HistoSelect: CONCH zero-shot tissue group
    question: Tensor | None = field(default=None, repr=False)  # HistoSelect: fixed question embedding
    fold: int | None = None  # fixed CV fold from a split file (PANDA); None -> folds drawn by fold_split


def read_slide_labels(path) -> dict[str, tuple[str, int, int, str]]:
    """PANDA split file (scripts/panda_split.py) -> {image_id: (split, label, fold, stratum)}.
    label 1 = ISUP >= 2 (user decision 2026-11-26); split "train" for the CV slides, "test" for the fixed
    test set (fold -1)."""
    with open(path) as fh:
        return {r["image_id"]: ("test" if r["split"] == "test" else "train", int(int(r["isup_grade"]) >= 2),
                                int(r["fold"]), f"isup{r['isup_grade']}") for r in csv.DictReader(fh)}


def slide_ids(cache_root, backbone: str) -> list[str]:
    return sorted(p.stem for p in (Path(cache_root) / backbone).glob("*.h5"))


@lru_cache(maxsize=4)
def _question(path: str) -> Tensor:
    return torch.from_numpy(np.load(path))


def load_slide(cache_root, backbone: str, slide_id: str, label_threshold: float | None = None,
               labels: dict | None = None) -> Slide:
    """``label_threshold``: patch tumour label = max lesion overlap >= t, from the stored overlaps (the
    primary threshold); None keeps the cached labels (overlap >= 0.10). ``labels`` (``read_slide_labels``):
    split, slide label, fold and stratum from a split file instead of the CAMELYON file names. PANDA patch
    label = Gleason 4 + 5 mask share >= ``label_threshold`` (user decision 2026-11-27), from /mask_fracs;
    slides without a mask keep their cached all-zero labels."""
    root = Path(cache_root)
    with h5py.File(root / backbone / f"{slide_id}.h5") as f:
        feats, coords, a = f["features"][:], f["coords"][:], dict(f.attrs)
        patch_labels, ids = f["patch_labels"][:], f["lesion_ids"][:]
    with h5py.File(root / "patches" / f"{slide_id}.h5") as f:
        overlap = tuple(f["overlap"][k][:] for k in ("rows", "lesion_ids", "fracs"))
        diam = f["overlap"]["lesion_diameter_um"][:] if "lesion_diameter_um" in f["overlap"] else np.zeros(0)
        fracs = f["mask_fracs"][:] if "mask_fracs" in f else None
    fold = None
    if labels is not None:
        split, label, fold, a["stratum"] = labels[slide_id]
        if fracs is not None and label_threshold is not None:
            patch_labels = (fracs[:, 4] + fracs[:, 5] >= label_threshold).astype(np.uint8)
    else:
        if label_threshold is not None:
            hit = max_overlap(len(feats), overlap[0], overlap[2]) >= label_threshold
            patch_labels = hit.astype(np.uint8)
        split = "test" if slide_id.startswith("test_") else "train"
        label = int(slide_id.startswith("tumor_")) if split == "train" else int(int(a["n_lesions"]) > 0)
    grid = grid_from_coords(coords, int(a["patch_size_level0"]))
    hs = root / "histoselect"  # written by scripts/histoselect_groups.py; absent -> None (other methods)
    groups = torch.from_numpy(np.load(hs / f"{slide_id}.npy").astype(np.int64)) \
        if (hs / f"{slide_id}.npy").exists() else None
    question = _question(str(hs / "question.npy")) if (hs / "question.npy").exists() else None
    if groups is not None and len(groups) != len(feats):
        raise ValueError(f"{slide_id}: {len(groups)} tissue groups for {len(feats)} patches")
    return Slide(slide_id, split, label, torch.from_numpy(feats), grid, str(a["stratum"]),
                 int(a["n_lesions"]), patch_labels, ids, overlap, diam, groups, question, fold)
