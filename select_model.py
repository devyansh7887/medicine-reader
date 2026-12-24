"""Select by utility, breaking exact ties by correct count then fewer substitutions."""

import csv
from pathlib import Path
from subprocess import run
import sys

with open("metrics.csv") as f:
    options = [
        r
        for r in csv.DictReader(f)
        if r["model"].endswith(("_bandit", "_threshold", "_supervised"))
    ]
best = max(
    options,
    key=lambda r: (float(r["utility"]), int(r["exact"]), -int(r["substitution"])),
)
view, mode = best["model"].split("_")
print("Selected", view, mode, flush=True)
Path("selection.txt").write_text(best["model"] + "\n")
run([sys.executable, "refit.py", "--view", view, "--policy", mode], check=True)
