"""Run from the submission root after generating features. No test data needed."""

import csv, json, re
from pathlib import Path
from collections import Counter
import numpy as np
from split import records, inputs
from model import canonical, fit, recognize, representation, logits, decide
from bandit import out_of_fold, returns, train_policy
from reward import REVIEW, key, outcome, PAYOFF


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def matrix(view):
    if view == "hog":
        return np.load("hog.npy")
    if view == "trocr":
        return np.load("features.npy")
    if view == "fusion":
        return np.hstack([matrix("trocr"), matrix("hog")])
    raise ValueError(view)


def bootstrap(delta, group):
    _, i = np.unique(group, return_inverse=True)
    sums = np.bincount(i, weights=delta)
    counts = np.bincount(i)
    ix = np.random.default_rng(42).integers(len(sums), size=(2000, len(sums)))
    return np.percentile(sums[ix].sum(1) / counts[ix].sum(1), [2.5, 97.5]).tolist()


def assess():
    y, v, g = inputs()
    truth = y[v]
    paths = [p.name for (p, _), use in zip(records(), v) if use]
    forms = canonical(y[~v])
    known = np.array([key(t) in forms for t in truth])
    valid = set(forms)
    freq = Counter(map(key, y[~v]))
    measures = []
    values = {}
    rows = [
        dict(filename=p, reference=t, support=freq[key(t)], group=int(a))
        for p, t, a in zip(paths, truth, g[v])
    ]

    def add(name, preds):
        assert len(preds) == len(truth)
        kinds = [outcome(str(a), b, valid) for a, b in zip(preds, truth)]
        counts = Counter(kinds)
        rewards = np.array([PAYOFF[k] for k in kinds])
        values[name] = rewards
        exact = np.array(kinds) == "correct"
        n = len(preds)
        auto = n - counts["review"]
        rec = dict(
            model=name,
            total=n,
            exact=int(exact.sum()),
            literal=int(np.sum(np.array(preds) == truth)),
            substitution=counts["substitution"],
            review=counts["review"],
            invalid=counts["invalid"],
            malformed=counts["malformed"],
            exact_rate=exact.mean(),
            coverage=auto / n,
            accepted_precision=exact.sum() / max(auto, 1),
            unseen_correct=int(exact[~known].sum()),
            utility=rewards.mean(),
        )
        measures.append(rec)
        for r, a in zip(rows, preds):
            r[name] = a
        print(
            name,
            rec["exact"],
            rec["substitution"],
            rec["review"],
            round(rec["utility"], 4),
            flush=True,
        )

    add("review_only", [REVIEW] * len(paths))
    add("most_frequent", [forms[freq.most_common(1)[0][0]]] * len(paths))
    with open("ocr.csv") as f:
        raw = {r["filename"]: r["prediction"] for r in csv.DictReader(f)}
    add("greedy", [raw[p] for p in paths])
    add("greedy_clean", [raw[p].strip(" .") for p in paths])
    details = {}
    for view in ("hog", "trocr", "fusion"):
        x = matrix(view)
        _, train, query = representation(x[~v], x[v])
        c, s, nn = recognize(fit(train, y[~v]), query)
        add(view + "_nn", nn)
        add(view + "_ridge", c[:, 0])
        o, stats = out_of_fold(x[~v], y[~v], g[~v])
        sup, rl = train_policy(o, stats, y[~v])
        r = returns(c, s, truth, forms)
        log = logits(s, sup)
        prob = np.exp(log - log.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        draws = (
            (
                np.random.default_rng(42).random((len(r), 8, 1))
                > prob.cumsum(1)[:, None, :]
            )
            .sum(2)
            .clip(0, 3)
        )
        samples = np.take_along_axis(r, draws, axis=1)
        add(view + "_supervised", decide(c, s, sup, forms))
        add(view + "_bandit", decide(c, s, rl, forms))
        # Same calibrated classifier, analytic threshold at p(correct) > .75.
        gated = [
            names[p[:3].argmax()] if p[:3].max() > 0.75 else REVIEW
            for names, p in zip(c, prob)
        ]
        add(view + "_threshold", gated)
        delta = values[view + "_bandit"] - values[view + "_supervised"]
        details[view] = dict(
            top3_hits=int((r.max(1) > 0).sum()),
            rescued_by_rank_2_or_3=int(((r[:, 0] < 0) & (r.max(1) > 0)).sum()),
            mixed_rewards_in_8=int((np.ptp(samples, axis=1) > 0).sum()),
            mixed_with_correct_in_8=int(
                ((samples.max(1) > 0) & (samples.min(1) < 0)).sum()
            ),
            avg_reward_variance=float(
                (prob * r * r).sum(1).mean() - ((prob * r).sum(1) ** 2).mean()
            ),
            expected_supervised_utility=float((prob * r).sum(1).mean()),
            oracle_utility=float(r.max(1).mean()),
            delta_vs_supervised=float(delta.mean()),
            paired_group_interval=bootstrap(delta, g[v]),
            delta_vs_threshold_interval=bootstrap(
                values[view + "_bandit"] - values[view + "_threshold"], g[v]
            ),
        )
        for i, row in enumerate(rows):
            row[view + "_2"] = c[i, 1]
            row[view + "_3"] = c[i, 2]
            row[view + "_p1"] = round(float(prob[i, 0]), 6)
    write("metrics.csv", measures)
    write("validation.csv", rows)
    Path("signal.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    assess()
