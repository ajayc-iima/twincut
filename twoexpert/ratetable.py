"""Kind-level cleavage rate table: the starting point of the forward model.

Every single-bond hypothesis of kind k under condition c gets the same rate, softmax(T[c])_k, and a share beta_c of
each spectrum is unexplained background. T and beta come from a small model (a shared vector plus an 8-dimensional
condition embedding) fitted with the forward model's own objective, listwise identification against same-formula
rivals plus the generative log-likelihood, for 4 epochs per seed. Here duplicate masses of one molecule are merged.
The graph network then learns per-bond corrections to this table (twoexpert.model).
"""
import math
import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

from .library import KINDS
from .spectra import ION

SEEDS = (1051, 1052, 1053)


def merged_library(lib):
    """Per-molecule unique (mass, kind) arrays of a bond library: offsets, mass, kind."""
    mass, kind, sizes = [], [], []
    for i in range(len(lib.ids)):
        m, k = lib.merged(i)
        mass.append(m)
        kind.append(k)
        sizes.append(len(m))
    return np.r_[0, np.cumsum(sizes)], np.concatenate(mass), np.concatenate(kind)


def _features():
    from numba import njit

    @njit
    def lower(masses, a, b, x):
        while a < b:
            mid = (a + b) // 2
            if masses[mid] < x:
                a = mid + 1
            else:
                b = mid
        return a

    @njit
    def fill(r, mol, offsets, mass, kind, c, precursor, centers, sigma, weight, counts, features):
        width = precursor[r] - 1.5
        begin = offsets[mol]
        limit = lower(mass, begin, offsets[mol + 1], width - (ION[1] if c[r] // 10 == 1 else ION[0]))
        for a in range(begin, limit):
            counts[kind[a]] += 1
        for j in range(centers.shape[1]):
            if weight[r, j] == 0:
                break
            x, sd = centers[r, j], sigma[r, j]
            a = lower(mass, begin, limit, x - 5 * sd)
            while a < limit and mass[a] < x + 5 * sd:
                d = (mass[a] - x) / sd
                features[j, kind[a]] += width * .39894228 / sd * math.exp(-.5 * d * d)
                a += 1

    @njit
    def batch(rows, mols, offsets, mass, kind, c, precursor, centers, sigma, weight):
        features = np.zeros((len(rows), mols.shape[1], centers.shape[1], 30), np.float32)
        counts = np.zeros((len(rows), mols.shape[1], 30), np.float32)
        for i, r in enumerate(rows):
            for j, m in enumerate(mols[i]):
                if m >= 0:
                    fill(r, m, offsets, mass, kind, c, precursor, centers, sigma, weight, counts[i, j], features[i, j])
        return counts, features

    return batch


def build_model():
    import torch
    from torch import nn

    class RateTable(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Parameter(torch.zeros(KINDS + 1))
            self.condition = nn.Embedding(20, 8)
            self.head = nn.Linear(8, KINDS + 1, bias=False)
            nn.init.normal_(self.head.weight, std=.02)

        def rates(self, c):
            p = self.shared + self.head(self.condition(c))
            return p[:, :-1].softmax(1), .02 + .96 * p[:, -1].sigmoid()

        def forward(self, c, counts, features, weight):
            rate, background = self.rates(c)
            norm = (counts * rate[:, None]).sum(-1)
            matched = (features * rate[:, None, None]).sum(-1)
            bg = background[:, None, None]
            ratio = bg + (1 - bg) * matched / norm[:, :, None].clamp_min(1e-12)
            ratio = torch.where(norm[:, :, None] > 0, ratio, 1.)
            return (weight[:, None] * ratio.log()).sum(-1)

    return RateTable


def fit(panels, merged, conditions, obs, seeds=SEEDS, epochs=4, lr=.012, tau=.35, lam=.35):
    """Returns {seed: dict(logbase [20, 30], bglogit [20])} in the forward model's parametrisation."""
    import torch
    torch.set_num_threads(2)
    batch_features = _features()
    RateTable = build_model()
    precursor, centers, sigma, weight = obs
    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = RateTable()
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(epochs):
            for batch in np.array_split(rng.permutation(len(panels)), math.ceil(len(panels) / 64)):
                selected = np.empty(len(batch), int)
                mols = np.full((len(batch), 6), -1, dtype=int)
                for j, b in enumerate(batch):
                    ix, target, neg = panels[b]
                    selected[j] = rng.choice(ix)
                    mols[j, 0] = target
                    k = min(5, len(neg))
                    mols[j, 1:k + 1] = rng.choice(neg, k, replace=False)
                counts, features = batch_features(selected, mols, *merged, conditions, precursor, centers, sigma,
                                                  weight)
                raw = model(torch.from_numpy(conditions[selected]), torch.from_numpy(counts),
                            torch.from_numpy(features), torch.from_numpy(weight[selected]))
                logits = (raw / tau).masked_fill(torch.from_numpy(mols < 0), -torch.inf)
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long)) \
                    - lam * raw[:, 0].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            p = model.shared + model.head(model.condition(torch.arange(20)))
            out[seed] = dict(logbase=p[:, :-1].log_softmax(1).numpy().astype("f4"),
                             bglogit=torch.logit(.02 + .96 * p[:, -1].sigmoid()).numpy().astype("f4"))
    return out
