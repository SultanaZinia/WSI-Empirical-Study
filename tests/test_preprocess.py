import logging

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from lesionbench.preprocess.annotations import lesions, max_feret, read_asap_xml, stratum
from lesionbench.preprocess.grid import patch_grid, patch_size_level0
from lesionbench.preprocess.labels import (
    class_fractions,
    label_patches,
    lesion_overlaps,
    merge_regions,
    region_shares,
    region_sizes_um,
)
from lesionbench.preprocess.tissue import otsu_threshold, tissue_mask

# --- tissue ---------------------------------------------------------------------------------------


def test_otsu_splits_two_modes():
    values = np.array([50] * 100 + [200] * 100, dtype=np.uint8)
    t = otsu_threshold(values)
    assert 50 <= t < 200
    assert ((values > t) == (values == 200)).all()


def test_otsu_constant_input_has_empty_upper_class():
    values = np.full(10, 7, dtype=np.uint8)
    assert not (values > otsu_threshold(values)).any()


def test_tissue_mask_drops_glass_and_adipose():
    thumb = np.full((20, 20, 3), 235, dtype=np.uint8)  # glass
    thumb[5:15, 5:15] = (220, 140, 190)  # H&E-pink tissue
    thumb[8:10, 8:10] = (250, 250, 250)  # adipose hole inside tissue
    expected = np.zeros((20, 20), dtype=bool)
    expected[5:15, 5:15] = True
    expected[8:10, 8:10] = False
    np.testing.assert_array_equal(tissue_mask(thumb), expected)


def test_tissue_mask_blank_slide_is_empty():
    assert not tissue_mask(np.full((8, 8, 3), 240, dtype=np.uint8)).any()



def _glass_with(*boxes):
    thumb = np.full((40, 40, 3), 235, dtype=np.uint8)
    for y0, y1, x0, x1 in boxes:
        thumb[y0:y1, x0:x1] = (220, 140, 190)
    return thumb


def test_tissue_mask_drops_thin_lines_keeps_porous_tissue():
    # 20 x 20 block riddled with 1-px glass holes (porous), and a 2 x 30 line
    thumb = _glass_with((2, 22, 2, 22), (30, 32, 2, 32))
    thumb[3:21:3, 3:21:3] = 235
    m = tissue_mask(thumb, um_per_px=10, min_width_um=30)  # needs a 3 x 3 solid part
    expected_block = np.ones((20, 20), dtype=bool)
    expected_block[1:19:3, 1:19:3] = False
    np.testing.assert_array_equal(m[2:22, 2:22], expected_block)  # whole component kept, holes and all
    assert not m[30:32].any()
    assert tissue_mask(thumb, um_per_px=10, min_width_um=20)[30:32, 2:32].all()  # 2 px wide survives 2 x 2



def test_tissue_mask_line_rule_spares_short_specks():
    # 1 x 30 line (300 um long) and a 1 x 2 speck (20 um), both too thin for a 3 x 3 opening
    thumb = _glass_with((2, 22, 2, 22), (30, 31, 2, 32), (36, 37, 30, 32))
    m = tissue_mask(thumb, um_per_px=10, min_width_um=30, line_length_um=200)
    assert m[2:22, 2:22].all() and not m[30].any() and m[36, 30:32].all()

def test_tissue_mask_drops_small_components_by_area():
    # 20 x 20 block = 400 px = 0.04 mm^2 at 10 um/px; 3 x 3 blob = 9 px = 0.0009 mm^2
    thumb = _glass_with((2, 22, 2, 22), (30, 33, 30, 33))
    m = tissue_mask(thumb, um_per_px=10, min_area_mm2=0.001)
    assert m[2:22, 2:22].all() and not m[30:33, 30:33].any()


def test_tissue_mask_median_removes_speckle_keeps_block():
    thumb = _glass_with((2, 22, 2, 22), (35, 36, 35, 36))  # one isolated tissue pixel
    m = tissue_mask(thumb, um_per_px=10, median_um=30)  # 3 x 3 window
    assert m[3:21, 3:21].all() and not m[35, 35]
    assert tissue_mask(thumb)[35, 35]  # without filtering the pixel stays

# --- grid -----------------------------------------------------------------------------------------


def test_patch_size_level0_camelyon16_scanners():
    assert patch_size_level0(256, 0.5, 0.243) == 527  # 526.75
    assert patch_size_level0(256, 0.5, 0.226) == 566  # 566.37


def test_patch_grid_keeps_cells_touching_tissue():
    # Slide 100 x 50 level-0 px, 20 px patches -> 5 x 2 full cells (the 10 px bottom strip is dropped).
    # Mask at downsample 10 -> shape (5, 10); one tissue pixel covers level-0 x 30-40, y 0-10,
    # which is 1 of the 4 mask pixels of cell (20, 0) -> tissue fraction 0.25.
    mask = np.zeros((5, 10), dtype=bool)
    mask[0, 3] = True
    mask[4, 0] = True  # in the partial bottom strip: no full patch there
    kw = dict(mask=mask, mask_downsample=10, level0_size=(100, 50), patch_size_l0=20)
    np.testing.assert_array_equal(patch_grid(**kw), [[20, 0]])
    np.testing.assert_array_equal(patch_grid(**kw, min_tissue_fraction=0.25), [[20, 0]])
    assert patch_grid(**kw, min_tissue_fraction=0.3).shape == (0, 2)


def test_patch_grid_row_major_order_and_dtype():
    coords = patch_grid(np.ones((5, 10), dtype=bool), 10, (100, 50), 20)
    assert coords.dtype == np.int64
    assert coords[:6].tolist() == [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [0, 20]]
    assert len(coords) == 10


# --- annotations ----------------------------------------------------------------------------------


def _asap(annotations):
    body = []
    for name, typ, group, pts in annotations:
        # write coordinates in reverse Order to check that the parser sorts them
        coords = "".join(
            f'<Coordinate Order="{i}" X="{x}" Y="{y}" />' for i, (x, y) in reversed(list(enumerate(pts)))
        )
        body.append(f'<Annotation Name="{name}" Type="{typ}" PartOfGroup="{group}">'
                    f"<Coordinates>{coords}</Coordinates></Annotation>")
    return ('<?xml version="1.0"?><ASAP_Annotations><Annotations>' + "".join(body)
            + '</Annotations><AnnotationGroups><Group Name="Tumor" PartOfGroup="None" />'
            "</AnnotationGroups></ASAP_Annotations>")


SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def test_read_asap_xml_groups_and_skips(tmp_path, caplog):
    xml = _asap([
        ("t0", "Polygon", "Tumor", SQUARE),
        ("t1", "Polygon", "_1", [(500, 500), (510, 500), (510, 510)]),
        ("hole", "Polygon", "Exclusion", [(40, 40), (60, 40), (60, 60), (40, 60)]),
        ("dot", "Dot", "None", [(5, 5)]),  # not a lesion group: ignored silently
        ("tdot", "Dot", "Tumor", [(5, 5)]),  # tumor dot: skipped with a warning
    ])
    p = tmp_path / "s.xml"
    p.write_text(xml)
    with caplog.at_level(logging.WARNING):
        tumor, exclusion = read_asap_xml(p)
    assert [t.area for t in tumor] == [10000, 50]
    assert [e.area for e in exclusion] == [400]
    assert "tdot" in caplog.text and "'dot'" not in caplog.text


def test_read_asap_xml_repairs_bowtie(tmp_path):
    p = tmp_path / "s.xml"
    p.write_text(_asap([("bow", "Polygon", "Tumor", [(0, 0), (10, 10), (10, 0), (0, 10)])]))
    (poly,), _ = read_asap_xml(p)
    assert poly.is_valid


def test_lesions_union_exclusion_and_order():
    tumor = [box(0, 1000, 100, 1100),  # lower on the slide -> id 1
             box(0, 0, 100, 100), box(50, 0, 150, 100)]  # overlapping -> one lesion, id 0
    comps = lesions(tumor, [box(40, 40, 60, 60)])
    assert len(comps) == 2
    assert comps[0].area == 150 * 100 - 400
    assert comps[1].bounds == (0, 1000, 100, 1100)


def test_lesions_exclusion_splits_a_lesion():
    comps = lesions([box(0, 0, 300, 100)], [box(100, 0, 200, 100)])
    assert [c.bounds for c in comps] == [(0, 0, 100, 100), (200, 0, 300, 100)]


def test_lesions_negative_slide():
    assert lesions([], []) == []
    assert lesions([], [], merge_px=10) == []


def test_lesions_merge_nearby_regions():
    # Gaps: a-b 10 px, b-c 10 px (chain), c-d 30 px.
    a, b, c, d = box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10), box(80, 0, 90, 10)
    assert len(lesions([a, b, c, d], [])) == 4
    assert len(lesions([a, b, c, d], [], merge_px=9.9)) == 4
    merged = lesions([d, c, b, a], [], merge_px=10)  # a-b-c chain into one lesion; d stays apart
    assert len(merged) == 2
    assert merged[0].area == 300 and merged[0].geom_type == "MultiPolygon"
    assert max_feret(merged[0]) == pytest.approx((50**2 + 10**2) ** 0.5)  # spans the whole group
    assert merged[1].bounds == (80, 0, 90, 10)


def test_merge_changes_stratum():
    # At 0.25 um/px (1 mm = 4000 px): two 400 px squares (diag 0.141 mm, ITC) 200 px = 0.05 mm apart.
    # Merged, the group spans 1000 x 400 px -> 0.269 mm, micro.
    a, b = box(0, 0, 400, 400), box(600, 0, 1000, 400)
    assert stratum(lesions([a, b], []), mpp0=0.25) == "itc"
    assert stratum(lesions([a, b], [], merge_px=75 / 0.25), mpp0=0.25) == "micro"


def test_max_feret_rectangle_diagonal():
    assert max_feret(box(0, 0, 3, 4)) == pytest.approx(5.0)
    assert max_feret(Polygon([(0, 0), (10, 0), (5, 1)])) == pytest.approx(10.0)


@pytest.mark.parametrize("w,h,expected", [
    (100, 100, "itc"),      # diag 141 px = 0.035 mm
    (480, 640, "itc"),      # diag 800 px = 0.2 mm exactly -> itc (AJCC: ITC <= 0.2 mm)
    (481, 640, "micro"),    # just over 0.2 mm -> micro
    (4800, 6400, "micro"),  # diag 8000 px = 2.0 mm exactly -> micro
    (6000, 6400, "macro"),
])
def test_stratum_thresholds(w, h, expected):
    assert stratum([box(0, 0, w, h)], mpp0=0.25) == expected  # 1 mm = 4000 px


def test_stratum_uses_largest_lesion_and_negative():
    assert stratum([box(0, 0, 10, 10), box(0, 0, 6000, 6400)], mpp0=0.25) == "macro"
    assert stratum([], mpp0=0.25) == "negative"


# --- labels ---------------------------------------------------------------------------------------

COORDS = np.array([[0, 0], [10, 0], [20, 0]])  # three 10 x 10 patches in a row


def test_label_patches_overlap_threshold():
    # Lesion 0 straddles patches 0 (overlap 20/100) and 1 (30/100).
    # Lesion 1 covers exactly 10/100 of patch 2: at the threshold -> positive.
    labels, ids, unlabeled = label_patches(COORDS, 10, [box(8, 0, 13, 10), box(20, 0, 21, 10)])
    assert labels.tolist() == [1, 1, 1]
    assert ids.tolist() == [0, 0, 1]
    assert labels.dtype == np.uint8 and ids.dtype == np.int32
    assert unlabeled == []


def test_label_patches_largest_overlap_wins_and_itc_is_logged(caplog):
    # Patch 0: lesion 0 overlaps 0.2, lesion 1 overlaps 0.5 -> lesion 1.
    # Lesion 2 is an ITC covering 5/100 of patch 2: below threshold.
    polys = [box(0, 0, 2, 10), box(5, 0, 10, 10), box(21, 0, 22, 5)]
    with caplog.at_level(logging.WARNING):
        labels, ids, unlabeled = label_patches(COORDS, 10, polys)
    assert labels.tolist() == [1, 0, 0]
    assert ids.tolist() == [1, -1, -1]
    assert unlabeled == [0, 2]
    assert "lesion 2" in caplog.text


def test_label_patches_merged_lesion_sums_its_parts():
    # One merged lesion made of two pieces inside patch 1: 6/100 + 6/100 = 0.12 -> positive.
    (lesion,) = lesions([box(10, 0, 13, 2), box(15, 0, 18, 2)], [], merge_px=5)
    labels, ids, unlabeled = label_patches(COORDS, 10, [lesion])
    assert ids.tolist() == [-1, 0, -1] and unlabeled == []


def test_label_patches_negative_slide_and_no_patches():
    labels, ids, unlabeled = label_patches(COORDS, 10, [])
    assert labels.tolist() == [0, 0, 0] and ids.tolist() == [-1, -1, -1] and unlabeled == []
    labels, ids, unlabeled = label_patches(np.zeros((0, 2)), 10, [box(0, 0, 5, 5)])
    assert len(labels) == 0 and unlabeled == [0]


def test_lesion_overlaps_keeps_every_pair_above_zero():
    # Lesion 0 covers 0.2 of patch 0 and 0.3 of patch 1; lesion 1 covers 0.05 of patch 2 (below the 10%
    # label threshold, but still stored); lesion 2 touches nothing.
    polys = [box(8, 0, 13, 10), box(21, 0, 22, 5), box(50, 50, 51, 51)]
    rows, ids, fracs = lesion_overlaps(COORDS, 10, polys)
    assert rows.tolist() == [0, 1, 2] and ids.tolist() == [0, 0, 1]
    np.testing.assert_allclose(fracs, [0.2, 0.3, 0.05], rtol=1e-6)
    assert rows.dtype == np.int64 and ids.dtype == np.int32 and fracs.dtype == np.float32


def test_lesion_overlaps_empty():
    rows, ids, fracs = lesion_overlaps(COORDS, 10, [])
    assert len(rows) == len(ids) == len(fracs) == 0


def test_patch_grid_offset_shifts_lattice():
    kw = dict(mask=np.ones((5, 10), dtype=bool), mask_downsample=10, level0_size=(100, 50), patch_size_l0=20)
    np.testing.assert_array_equal(patch_grid(**kw, offset_l0=0), patch_grid(**kw))
    shifted = patch_grid(**kw, offset_l0=10)
    assert shifted[0].tolist() == [10, 10]
    assert shifted.shape == (8, 2)  # 100x50 slide, 20px cells from (10,10): 4 columns x 2 rows


def test_class_fractions_counts_each_value():
    win = np.zeros((4, 5), np.uint8)  # 20 px: 10 background, 6 Gleason 3, 4 Gleason 4
    win[0, :] = 3
    win[1, :1] = 3
    win[2, :4] = 4
    np.testing.assert_allclose(class_fractions(win, 6), [0.5, 0, 0, 0.3, 0.2, 0])
    assert class_fractions(win, 6).dtype == np.float32


def test_class_fractions_rejects_out_of_range_value():
    with pytest.raises(ValueError, match="outside 0..5"):
        class_fractions(np.full((2, 2), 6, np.uint8), 6)


def _row_mask(starts, width=5, length=200):
    m = np.zeros((9, length), bool)
    for x in starts:
        m[4, x:x + width] = True
    return m


def test_merge_regions_links_closer_than_merge_distance_transitively():
    # px 2 um, merge 75 um: A-B gap 52 um, B-C 72 um (linked), A-C 132 um (linked only through B), C-D 132 um
    lab, n = merge_regions(_row_mask([10, 40, 80, 150]), 75.0, 2.0)
    assert n == 2
    assert lab[4, 10] == lab[4, 40] == lab[4, 80] != lab[4, 150]


def test_merge_regions_threshold_is_strict():
    near = _row_mask([0, 37], width=1)  # pixel centres 37 px = 74 um apart
    far = _row_mask([0, 38], width=1)  # 38 px = 76 um
    assert merge_regions(near, 75.0, 2.0)[1] == 1
    assert merge_regions(far, 75.0, 2.0)[1] == 2
    assert merge_regions(np.zeros((3, 3), bool), 75.0, 2.0)[1] == 0


def test_region_sizes_use_mask_pixels_only():
    m = np.zeros((5, 40), bool)
    m[2, 0:10] = True  # collinear line of 10 pixels
    m[0, 30] = True  # single pixel, far away
    lab, n = merge_regions(m, 10.0, 2.0)
    diam, area = region_sizes_um(lab, m, n, 2.0)
    assert n == 2
    assert diam.tolist() == [20.0, 2.0] and area.tolist() == [40.0, 4.0]


def test_region_shares_reads_regions_at_downsample():
    lab = np.array([[1, 1, 2, 2]] * 4)
    lab[3, 3] = 0
    w = np.zeros((4, 4), bool)
    w[0, 0] = w[0, 3] = w[1, 2] = True  # level-0 x 2, 5, 4 -> label columns 1, 2, 2
    w[3, 3] = True  # (x 5, y 3) -> label (1, 2) = region 2
    np.testing.assert_allclose(region_shares(w, lab, 2, 0, 2, 2), [0, 1 / 16, 3 / 16])
    w2 = np.zeros((2, 2), bool)
    w2[1, 1] = True  # (x 7, y 7) -> label (3, 3) = 0: outside every region
    np.testing.assert_allclose(region_shares(w2, lab, 6, 6, 2, 2), [0.25, 0, 0])
