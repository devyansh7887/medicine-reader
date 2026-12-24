"""Check schema, coverage, order, duplicates, and action membership without labels."""

import csv
from pathlib import Path
from predict import lexicon, EXTENSIONS
from reward import REVIEW

with open("preds.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    assert r.fieldnames == ["filename", "prediction"]
    rows = list(r)
expected = sorted(
    p.name
    for p in Path("Dataset/Test_Set_500").iterdir()
    if p.suffix.lower() in EXTENSIONS
)
assert [r["filename"] for r in rows] == expected
allowed = set(lexicon("lexicon.txt").values()) | {REVIEW}
assert all(r["prediction"] in allowed and len(r) == 2 for r in rows)
print(
    "Verified",
    len(rows),
    "unique files;",
    sum(r["prediction"] == REVIEW for r in rows),
    "reviews",
)
