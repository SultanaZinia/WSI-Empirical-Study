"""Extract the slides of a PANDA split file from the Kaggle zip.

    python scripts/panda_extract.py <prostate-cancer-grade-assessment.zip> <split.csv> <out_dir>

Images go to OUT/images/<id>.tif (renamed from .tiff so preprocess.py and extract_features.py read them
unchanged; OpenSlide detects the format from the content), masks to OUT/masks/<id>_mask.tiff. A file already
present with the size recorded in the zip is skipped, so a rerun resumes. Reading a member to the end checks
its CRC.
"""
import csv
import shutil
import sys
import zipfile
from pathlib import Path

zip_path, split_csv, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
rows = list(csv.DictReader(open(split_csv)))
for sub in ("images", "masks"):
    (out / sub).mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path) as z:
    names = set(z.namelist())
    jobs = [(f"train_images/{r['image_id']}.tiff", out / "images" / f"{r['image_id']}.tif") for r in rows]
    jobs += [(f"train_label_masks/{r['image_id']}_mask.tiff", out / "masks" / f"{r['image_id']}_mask.tiff")
             for r in rows if r["has_mask"] == "1"]
    missing = [m for m, _ in jobs if m not in names]
    if missing:
        raise SystemExit(f"{len(missing)} files of the split are not in the zip, e.g. {missing[:3]}")
    n_new = 0
    for member, dst in jobs:
        info = z.getinfo(member)
        if dst.exists() and dst.stat().st_size == info.file_size:
            continue
        tmp = dst.with_name(dst.name + ".tmp")
        with z.open(info) as src, open(tmp, "wb") as fh:
            shutil.copyfileobj(src, fh, 16 << 20)
        tmp.replace(dst)
        n_new += 1

n_img, n_mask = len(list((out / "images").glob("*.tif"))), len(list((out / "masks").glob("*_mask.tiff")))
print(f"extracted {n_new} new files; on disk: {n_img} images, {n_mask} masks "
      f"(split: {len(rows)} slides, {sum(r['has_mask'] == '1' for r in rows)} with mask)")
if n_img != len(rows) or n_mask != sum(r["has_mask"] == "1" for r in rows):
    raise SystemExit("file count on disk does not match the split")
