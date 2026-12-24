"""One crop, one action. The environment retains the reference privately."""

import re
from dataclasses import dataclass
import numpy as np

REVIEW = "[REVIEW]"
PAYOFF = {
    "correct": 1.0,
    "substitution": -4.0,
    "invalid": -1.0,
    "review": -0.25,
    "malformed": -5.0,
}


def key(s):
    # Preserve dosage, punctuation and word boundaries. Reject controls BEFORE this.
    return " ".join(s.casefold().split())


def valid_text(s):
    return (
        type(s) is str
        and 1 <= len(s) <= 80
        and re.fullmatch(r"[A-Za-z0-9 %().:/+\-]+", s) is not None
        and re.search("[A-Za-z]", s) is not None
    )


def outcome(action, target, vocab):
    if type(action) is str and action == REVIEW:
        return "review"
    if not valid_text(action):
        return "malformed"
    a = key(action)
    if a == key(target):
        return "correct"
    if a in vocab:
        return "substitution"
    # Free OCR diagnostic only. The bandit rejects ALL out-of-set actions.
    return "invalid"


@dataclass(frozen=True)
class Observation:
    features: tuple
    actions: tuple


class MedicineBandit:
    """Context is a frozen image representation plus candidate statistics."""

    def __init__(self, contexts, targets, vocabulary, seed=42):
        if not contexts or len(contexts) != len(targets):
            raise ValueError("one reference per observation required")
        self.contexts = contexts
        self._targets = tuple(targets)
        self._vocab = frozenset(map(key, vocabulary))
        self.rng = np.random.default_rng(seed)
        self._index = None
        for c, t in zip(contexts, targets):
            if not valid_text(t):
                raise ValueError("invalid reference")
            if (
                c.actions[-1] != REVIEW
                or len(set(map(key, c.actions))) != len(c.actions)
                or any(
                    not valid_text(a) or key(a) not in self._vocab
                    for a in c.actions[:-1]
                )
            ):
                raise ValueError("invalid action set")

    def reset(self, index=None):
        self._index = (
            int(self.rng.integers(len(self.contexts))) if index is None else index
        )
        return self.contexts[self._index]

    def step(self, action):
        if self._index is None:
            raise RuntimeError("reset before each decision")
        i, self._index = self._index, None
        # Only the listed names or the explicit review token are reachable.
        if type(action) is not str or action not in self.contexts[i].actions:
            kind = "malformed"
        else:
            kind = outcome(action, self._targets[i], self._vocab)
        return None, PAYOFF[kind], True, False, {"outcome": kind}
