"""Patch labels and lesion ids from lesion polygons."""

import logging

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from shapely.geometry.base import BaseGeometry

log = logging.getLogger(__name__)


def lesion_overlaps(
    coords: np.ndarray, patch_size_l0: int, lesion_polys: list[BaseGeometry]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every (patch, lesion) pair with overlap > 0, ordered by lesion then patch row.

    Returns (patch rows int64, lesion ids int32, overlap float32), where overlap is
    ``Area(patch ∩ lesion) / Area(patch)``. Evaluation-only: lets LSR be computed at any overlap threshold.
    """
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    ps = patch_size_l0
    boxes = shapely.box(coords[:, 0], coords[:, 1], coords[:, 0] + ps, coords[:, 1] + ps)
    tree = shapely.STRtree(boxes)
    rows, ids, fracs = [], [], []
    for m, lesion in enumerate(lesion_polys):
        idx = np.sort(tree.query(lesion, predicate="intersects"))
        frac = shapely.area(shapely.intersection(boxes[idx], lesion)) / (ps * ps)
        keep = frac > 0
        rows.append(idx[keep])
        ids.append(np.full(keep.sum(), m))
        fracs.append(frac[keep])
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return (np.concatenate(rows).astype(np.int64), np.concatenate(ids).astype(np.int32),
            np.concatenate(fracs).astype(np.float32))


def label_patches(
    coords: np.ndarray,
    patch_size_l0: int,
    lesion_polys: list[BaseGeometry],
    overlap_threshold: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Label each patch from its overlap with the lesions.

    A patch is positive when ``Area(patch ∩ lesion) / Area(patch) >= overlap_threshold``. Its ``lesion_id``
    is the lesion with the largest overlap (ties go to the lower id); negatives get -1.

    Returns (patch_labels uint8 (N,), lesion_ids int32 (N,), ids of lesions left with no positive patch).
    Those lesions are logged, not dropped: they stay in lesion-level denominators.
    """
    n = len(np.asarray(coords).reshape(-1, 2))
    lesion_ids = np.full(n, -1, dtype=np.int32)
    best = np.zeros(n)
    rows, ids, fracs = lesion_overlaps(coords, patch_size_l0, lesion_polys)
    for r, m, frac in zip(rows, ids, fracs.astype(float), strict=True):
        if frac >= overlap_threshold and frac > best[r]:
            best[r] = frac
            lesion_ids[r] = m

    unlabeled = sorted(set(range(len(lesion_polys))) - set(lesion_ids[lesion_ids >= 0].tolist()))
    for m in unlabeled:
        log.warning("lesion %d (area %.0f px^2) has no positive patch", m, lesion_polys[m].area)
    return (lesion_ids >= 0).astype(np.uint8), lesion_ids, unlabeled


def class_fractions(window: np.ndarray, n_classes: int) -> np.ndarray:
    """Share of each label value 0..n_classes-1 in one patch of a label mask (e.g. PANDA), shape (n_classes,).

    Raises on a value outside the range instead of dropping it, so a wrong mask format cannot pass silently.
    """
    counts = np.bincount(np.asarray(window).ravel(), minlength=n_classes)
    if len(counts) > n_classes:
        raise ValueError(f"mask value {len(counts) - 1} outside 0..{n_classes - 1}")
    return (counts / counts.sum()).astype(np.float32)


def merge_regions(mask: np.ndarray, merge_um: float, px_um: float) -> tuple[np.ndarray, int]:
    """Regions of a binary label mask (e.g. PANDA Gleason 4/5): parts whose closest edges are less than
    ``merge_um`` apart are one region, transitively. As in the CAMELYON16 evaluation: pixels closer than
    merge_um / 2 to the mask, 8-connected. Returns (label map, n); labels 1..n also cover the gaps between
    merged parts, so read a pixel's region only where ``mask`` is True."""
    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    near = ndimage.distance_transform_edt(~mask, sampling=px_um) < merge_um / 2
    lab, n = ndimage.label(near, structure=np.ones((3, 3), bool))
    return lab.astype(np.int32), int(n)


def region_sizes_um(lab: np.ndarray, mask: np.ndarray, n: int, px_um: float) -> tuple[np.ndarray, np.ndarray]:
    """(max Feret diameter, area) of regions 1..n from their mask pixels only. Diameter = largest distance
    between two pixel centres + one pixel, so a single pixel measures ``px_um``."""
    diam, area = np.zeros(n), np.zeros(n)
    for r, sl in enumerate(ndimage.find_objects(lab, max_label=n)):
        pts = np.argwhere((lab[sl] == r + 1) & mask[sl])
        area[r] = len(pts) * px_um**2
        if len(pts) > 3:
            try:
                pts = pts[ConvexHull(pts).vertices]
            except QhullError:  # collinear: the extremes hold the farthest pair
                pts = pts[[pts[:, 0].argmin(), pts[:, 0].argmax(), pts[:, 1].argmin(), pts[:, 1].argmax()]]
        diam[r] = ((pdist(pts).max() if len(pts) > 1 else 0.0) + 1) * px_um
    return diam, area


def region_shares(window: np.ndarray, lab: np.ndarray, x0: int, y0: int, ds: int, n: int) -> np.ndarray:
    """Share of one level-0 patch (``window`` bool, True = region class, top-left (x0, y0)) in each region of
    a label map at downsample ``ds``; shape (n + 1,), index r = region r, index 0 = class pixels outside
    every region (lost at the coarser level)."""
    ys, xs = np.nonzero(window)
    r = lab[np.minimum((y0 + ys) // ds, lab.shape[0] - 1), np.minimum((x0 + xs) // ds, lab.shape[1] - 1)]
    return np.bincount(r, minlength=n + 1) / window.size
