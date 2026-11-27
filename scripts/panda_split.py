"""Fixed PANDA Radboud split: ISUP-stratified 20% test (slides with a mask only) + 5 CV folds on the rest.

    python scripts/panda_split.py <labels_6th_place.csv> <file_list.csv> <out.csv>

labels_6th_place.csv = label file of the 6th-place Kaggle solution (github
analokmaus/kaggle-panda-challenge-public, train.csv, md5 5e4bfc78bda9603d2e2faf3ed4b21dfa; the file kaiko eva
uses). Slides with noise_ratio_10 == 0 are dropped, leaving the 9,555-slide set of UNI (Chen et al. 2024).
file_list.csv = Kaggle file listing, used to see which slides have train_label_masks/. Writes one row per
cleaned Radboud slide: image_id, isup_grade, gleason_score, has_mask, split (test | cv), fold (validation fold
0-4 of a cv slide, -1 for test). Masks are needed only to score test slides, so slides without a mask can only
be in cv.
"""
import csv
import sys
from collections import Counter

from sklearn.model_selection import train_test_split

from lesionbench.splits import make_folds

SEED, TEST_FRAC, N_FOLDS = 0, 0.2, 5

labels_csv, files_csv, out_csv = sys.argv[1:4]
clean = [r for r in csv.DictReader(open(labels_csv)) if r["noise_ratio_10"] != "0"]
assert len(clean) == 9555, f"expected the 9,555-slide cleaned set, got {len(clean)}"
rows = {r["image_id"]: r for r in clean if r["data_provider"] == "radboud"}
masked = {r["name"].split("/")[1].removesuffix("_mask.tiff")
          for r in csv.DictReader(open(files_csv)) if r["name"].startswith("train_label_masks/")}
isup = {i: int(r["isup_grade"]) for i, r in rows.items()}

with_mask = sorted(i for i in isup if i in masked)
_, test = train_test_split(with_mask, test_size=TEST_FRAC, stratify=[isup[i] for i in with_mask],
                           random_state=SEED)
test = set(test)
cv = sorted(set(isup) - test)
fold_of = {}
for f, (_, val) in enumerate(make_folds(cv, [isup[i] for i in cv], N_FOLDS, SEED)):
    fold_of.update(dict.fromkeys(val, f))

assert not test & set(cv) and test | set(cv) == set(isup), "test and cv must partition the slides"
assert test <= masked, "every test slide needs a mask"
assert sorted(fold_of) == cv, "every cv slide must be in exactly one validation fold"

with open(out_csv, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["image_id", "isup_grade", "gleason_score", "has_mask", "split", "fold"])
    for i in sorted(isup):
        w.writerow([i, isup[i], rows[i]["gleason_score"], int(i in masked),
                    "test" if i in test else "cv", -1 if i in test else fold_of[i]])

print(f"radboud {len(isup)} (with mask {len(with_mask)}) -> test {len(test)}, cv {len(cv)}")
print("test ISUP", dict(sorted(Counter(isup[i] for i in test).items())))
print("cv   ISUP", dict(sorted(Counter(isup[i] for i in cv).items())))
print("val fold sizes", dict(sorted(Counter(fold_of.values()).items())))
