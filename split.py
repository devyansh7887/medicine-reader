"""Group high-similarity training crops before assigning validation or OOF folds."""

import hashlib
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from model import transform

data = Path("Dataset")


def records():
    with (data / "Train_Label.csv").open(encoding="utf-8-sig") as f:
        return [
            (data / "Train_Set" / r["Images"], r["Text"].strip())
            for r in csv.DictReader(f)
        ]


def inputs():
    rows = records()
    with open("split.csv") as f:
        manifest = list(csv.DictReader(f))
    assert [p.name for p, _ in rows] == [r["filename"] for r in manifest]
    return (
        np.array([s for _, s in rows]),
        np.array([r["fold"] == "val" for r in manifest]),
        np.array([int(r["group"]) for r in manifest]),
    )


def groups(x, ids):
    parents = list(range(len(x)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for i, k in enumerate(ids):
        parents[i] = first.setdefault(k, i)
    # Mean center only for unsupervised duplicate grouping. Model means are fold-local.
    z = transform(x, x.mean(axis=0))
    for start in range(0, len(z), 256):
        ii, jj = np.where(z[start : start + 256] @ z.T >= 0.85)
        for i, j in zip(ii + start, jj):
            if i > j:
                a, b = root(int(i)), root(int(j))
                parents[max(a, b)] = min(a, b)
    return np.array([root(i) for i in range(len(x))])


if __name__ == "__main__":
    rows = records()
    ids = [
        hashlib.sha256(Image.open(p).convert("L").tobytes()).hexdigest()
        for p, _ in rows
    ]
    g = groups(np.load("hog.npy"), ids)
    keys = np.unique(g)
    np.random.default_rng(42).shuffle(keys)
    end = np.argmin(abs(np.cumsum(np.bincount(g)[keys]) - len(rows) * 0.2)) + 1
    valid = set(keys[:end])
    with open("split.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["filename", "sha256", "group", "fold"])
        for (p, _), k, a in zip(rows, ids, g):
            w.writerow([p.name, k, a, "val" if a in valid else "train"])
    print(len(keys), len(rows), len(valid), sum(a in valid for a in g))
