"""Feature centering, kernel ridge recognition and a selective decision head."""

import numpy as np
from collections import Counter
from reward import key, REVIEW


def canonical(names):
    counts = Counter(names)
    forms = {}
    for name in sorted(counts, key=lambda x: (-counts[x], x)):
        forms.setdefault(key(name), name)
    return forms


def transform(x, center):
    if len(center) == 7308:
        a = transform(x[:, :4608], center[:4608])
        b = transform(x[:, 4608:], center[4608:])
        return np.hstack([a * np.float32(np.sqrt(0.7)), b * np.float32(np.sqrt(0.3))])
    z = (x - center).reshape(len(x), 3 if len(center) == 4608 else 1, -1)
    z /= np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-7)
    return z.reshape(len(x), -1) / np.float32(np.sqrt(z.shape[1]))


def representation(train, query):
    center = train.mean(axis=0)
    return center, transform(train, center), transform(query, center)


def kernel(cos):
    return np.exp(2 * (cos - 1)) + 0.25 * cos


def fit(x, names):
    forms = canonical(names)
    keys = sorted(forms)
    classes = np.array([forms[k] for k in keys])
    idx = {k: i for i, k in enumerate(keys)}
    y = np.array([idx[key(a)] for a in names])
    design = np.eye(len(keys), dtype=np.float32)[y]
    mat = kernel(x @ x.T)
    mat.flat[:: len(x) + 1] += 0.1
    coef = np.linalg.solve(mat, design)
    return dict(x=x, classes=classes, y=y, coef=coef)


def recognize(model, q):
    cos = q @ model["x"].T
    scores = kernel(cos) @ model["coef"]
    nearest = np.argmax(cos, axis=1)
    nn = model["y"][nearest]
    ranks = np.argsort(-scores, axis=1)[:, :4]
    top = np.take_along_axis(scores, ranks, axis=1)
    support = np.bincount(model["y"], minlength=len(model["classes"]))
    data = []
    for j in range(3):
        idx = ranks[:, j]
        best_cos = np.max(
            np.where(model["y"][None, :] == idx[:, None], cos, -2), axis=1
        )
        data.append(
            np.stack(
                [
                    top[:, j],
                    top[:, 0],
                    top[:, 1],
                    top[:, 2],
                    top[:, j] - top[:, 1 if j == 0 else 0],
                    best_cos,
                    cos.max(1),
                    idx == nn,
                    np.log1p(support[idx]),
                    np.full(len(q), j == 0),
                    np.full(len(q), j == 1),
                ],
                axis=1,
            )
        )
    return (
        model["classes"][ranks[:, :3]],
        np.stack(data, axis=1).astype("f"),
        model["classes"][nn],
    )


def logits(stats, policy):
    z = (stats - policy["mu"]) / policy["sd"]
    hidden = np.tanh(z @ policy["w1"] + policy["b1"])
    names = (hidden @ policy["w2"] + policy["b2"]).squeeze(-1)
    return np.column_stack([names, np.zeros(len(z), dtype="f")])


def decide(candidates, stats, policy, forms, mode="bandit"):
    scores = logits(stats, policy)
    out = []
    for names, row in zip(candidates, scores):
        # Never silently substitute a second choice if the winning name is absent.
        j = int(row.argmax())
        if mode == "threshold":
            prob = np.exp(row - row.max())
            if prob[j] / prob.sum() <= 0.75:
                j = 3
        out.append(forms.get(key(names[j]), REVIEW) if j < 3 else REVIEW)
    return out
