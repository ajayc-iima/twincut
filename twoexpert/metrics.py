"""Tie-aware retrieval metrics and molecule-cluster bootstrap intervals.

Every score array has shape [spectra, 256]; cells outside a candidate list are -inf. `labels` marks the correct
candidate (exactly one per row).
"""
import numpy as np


def hit1(scores, labels):
    """Hit@1 with ties credited fractionally: 1/t if the target is among t candidates tied at the top."""
    top = scores == scores.max(1, keepdims=True)
    return (top & labels).sum(1) / top.sum(1)


def hitk(scores, labels, k):
    """Expected Hit@k when ties are broken uniformly at random."""
    truth = scores[labels][:, None]
    ahead = (scores > truth).sum(1)
    tie = (scores == truth).sum(1)
    return np.clip((k - ahead) / tie, 0, 1)


def macro(values, keys):
    """Molecule-averaged mean: every molecule (InChIKey first block) counts once."""
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return float(np.average(values, weights=1 / cnt[inv]))


def bootstrap_ci(values, keys, macro_average=False, resamples=2500, seed=1051):
    """95% interval of a per-spectrum mean (or molecule-averaged mean) by resampling molecules with replacement.

    For a paired difference pass the per-spectrum difference of two systems."""
    _, inv = np.unique(keys, return_inverse=True)
    n = np.bincount(inv)
    total = np.bincount(inv, weights=values)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(resamples):
        idx = rng.integers(len(n), size=len(n))
        boot.append((total[idx] / n[idx]).mean() if macro_average else total[idx].sum() / n[idx].sum())
    return np.quantile(boot, [.025, .975]).tolist()


def summary(hits, keys, sodium=None):
    out = dict(spectra=int(len(hits)), molecules=int(len(np.unique(keys))), top1=float(hits.mean()),
               top1_macro=macro(hits, keys), top1_ci=bootstrap_ci(hits, keys))
    if sodium is not None:
        out["protonated"] = float(hits[~sodium].mean()) if (~sodium).any() else None
        out["sodiated"] = float(hits[sodium].mean()) if sodium.any() else None
    return out


def contrast(a, b, keys):
    """Paired difference a - b (per spectrum and molecule-averaged) with molecule-cluster bootstrap intervals."""
    d = a - b
    return dict(diff=float(d.mean()), ci=bootstrap_ci(d, keys),
                diff_macro=macro(d, keys), ci_macro=bootstrap_ci(d, keys, macro_average=True))
