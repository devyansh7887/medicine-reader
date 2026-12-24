"""Refit locked model on all labelled training rows and save portable arrays."""

import argparse
from pathlib import Path
import numpy as np
from model import canonical, fit, transform
from split import inputs
from bandit import out_of_fold, train_policy
from evaluate import matrix

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=["trocr", "fusion", "hog"], required=True)
    parser.add_argument(
        "--policy", choices=["threshold", "bandit", "supervised"], required=True
    )
    args = parser.parse_args()
    y, _, g = inputs()
    x = matrix(args.view)
    c, s = out_of_fold(x, y, g)
    sup, rl = train_policy(c, s, y)
    policy = rl if args.policy == "bandit" else sup
    mu = x.mean(0)
    m = fit(transform(x, mu), y)
    np.savez_compressed(
        "reader.npz", **m, **policy, center=mu, view=args.view, mode=args.policy
    )
    Path("lexicon.txt").write_text(
        "".join(a + "\n" for _, a in sorted(canonical(y).items())), encoding="utf-8"
    )
