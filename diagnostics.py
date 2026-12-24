"""Selection diagnostics on stored validation results. No image data needed."""

import csv
import numpy as np
from evaluate import write, bootstrap
from reward import key, REVIEW

with open("validation.csv") as f:
    rows = list(csv.DictReader(f))
with open("metrics.csv") as f:
    results = list(csv.DictReader(f))
g = np.array([int(r["group"]) for r in rows])
y = np.array([key(r["reference"]) for r in rows])
support = np.array([int(r["support"]) for r in rows])
by_support = []
sensitivity = []
for record in results:
    name = record["model"]
    if name in ("greedy", "greedy_clean"):
        continue
    p = np.array([key(r[name]) for r in rows])
    correct = p == y
    wrong = (~correct) & (p != key(REVIEW))
    review = p == key(REVIEW)
    for subset, mask in [
        ("unseen", support == 0),
        ("rare", (support >= 1) & (support < 5)),
        ("frequent", support >= 5),
    ]:
        by_support.append(
            dict(
                model=name,
                subset=subset,
                n=int(mask.sum()),
                correct=int(correct[mask].sum()),
                substitutions=int(wrong[mask].sum()),
                review=int(review[mask].sum()),
            )
        )
    sensitivity.append(
        dict(
            model=name,
            **{
                f"cost_{cost}": (correct - cost * wrong - 0.25 * review).mean()
                for cost in [2, 4, 8]
            },
        )
    )
write("slices.csv", by_support)
write("costs.csv", sensitivity)

curves = []
for view in ("hog", "trocr", "fusion"):
    p = np.array([key(r[view + "_ridge"]) for r in rows])
    confidence = np.array([float(r[view + "_p1"]) for r in rows])
    ix = np.argsort(-confidence, kind="stable")
    a = np.array([key(r[view + "_bandit"]) for r in rows])
    accepted = a != key(REVIEW)
    for n in [int(accepted.sum())] + [round(len(y) * i / 10) for i in range(1, 11)]:
        take = ix[:n]
        right = int((p[take] == y[take]).sum())
        curves.append(
            dict(
                model=view,
                accepted=n,
                errors=n - right,
                coverage=n / len(y),
                error_given_accepted=(n - right) / max(n, 1),
            )
        )
    take = ix[: accepted.sum()]
    difference = ((a != y) & accepted).astype(int)
    difference[take] -= (p[take] != y[take]).astype(int)
    print(
        view,
        "matched acceptance",
        accepted.sum(),
        "extra errors for bandit",
        difference.sum(),
        "95% interval per crop",
        bootstrap(difference, g),
    )
write("coverage.csv", curves)
