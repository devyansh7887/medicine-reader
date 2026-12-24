"""Exact contextual-bandit update with a fixed supervised reference policy."""

import torch
import numpy as np
from model import fit, recognize, representation
from reward import key, MedicineBandit, Observation, REVIEW


def out_of_fold(x, y, groups):
    """Candidate scores for a crop never come from a model fit on its group."""
    ids = np.unique(groups)
    np.random.default_rng(2026).shuffle(ids)
    c = np.empty((len(y), 3), dtype=y.dtype)
    s = None
    for chunk in np.array_split(ids, 4):
        held = np.isin(groups, chunk)
        _, train, q = representation(x[~held], x[held])
        names, stats, _ = recognize(fit(train, y[~held]), q)
        if s is None:
            s = np.empty((len(y), *stats.shape[1:]), "f")
        c[held] = names
        s[held] = stats
    return c, s


def returns(c, s, y, vocab=None):
    observations = [
        Observation(tuple(map(tuple, z)), tuple(map(str, row)) + (REVIEW,))
        for z, row in zip(s, c)
    ]
    env = MedicineBandit(
        observations, list(map(str, y)), list(map(str, y if vocab is None else vocab))
    )
    r = np.empty((len(y), 4), "f")
    for i, obs in enumerate(observations):
        for j, a in enumerate(obs.actions):
            env.reset(i)
            r[i, j] = env.step(a)[1]
    return r


def train_policy(c, s, y):
    """First distill the correct index, then optimize expected utility."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    r = torch.tensor(returns(c, s, y))
    mu = s.mean((0, 1))
    sd = s.std((0, 1)).clip(0.0001)
    x = torch.tensor((s - mu) / sd)
    head = torch.nn.Sequential(
        torch.nn.Linear(x.shape[-1], 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
    )

    def score():
        return torch.cat([head(x).squeeze(-1), torch.zeros(len(y), 1)], 1)

    def export():
        return dict(
            mu=mu,
            sd=sd,
            w1=head[0].weight.detach().numpy().T.copy(),
            b1=head[0].bias.detach().numpy().copy(),
            w2=head[2].weight.detach().numpy().T.copy(),
            b2=head[2].bias.detach().numpy().copy(),
        )

    opt = torch.optim.AdamW(head.parameters(), lr=0.025)
    for _ in range(160):
        loss = torch.nn.functional.cross_entropy(score(), r.argmax(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    supervised = export()
    ref = score().detach().log_softmax(1)
    opt = torch.optim.AdamW(head.parameters(), lr=0.009)
    for _ in range(100):
        logp = score().log_softmax(1)
        obj = (logp.exp() * (r - 0.3 * (logp - ref))).sum(1).mean()
        opt.zero_grad()
        (-obj).backward()
        opt.step()
    return supervised, export()
