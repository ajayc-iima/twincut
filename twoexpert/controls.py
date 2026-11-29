"""Controls that a ranker must pass to show it reads the spectrum and ignores candidate order."""
import numpy as np


def swap_donors(keys, sodium, precursor):
    """For each spectrum, the spectrum of the same ion type with the nearest precursor m/z whose molecule differs.

    Scoring a candidate list against its donor's spectrum keeps the list, the formula and the precursor mass almost
    unchanged but removes the information that identifies the structure."""
    out = np.empty(len(keys), int)
    for ion in (False, True):
        ix = np.flatnonzero(sodium == ion)
        o = ix[np.argsort(precursor[ix], kind="stable")]
        pos = {int(v): k for k, v in enumerate(o)}
        for i in ix:
            k = pos[int(i)]
            best, bd = None, np.inf
            for step in range(1, len(o)):
                for j in (k - step, k + step):
                    if 0 <= j < len(o) and keys[o[j]] != keys[i]:
                        d = abs(precursor[o[j]] - precursor[i])
                        if d < bd:
                            best, bd = o[j], d
                if best is not None:
                    break
            out[i] = best
    return out


def permute_lists(arrays, valid, seed):
    """Shuffle every candidate list (the same permutation for all arrays of a spectrum).

    arrays: dict of [n, 256] arrays (scores or labels). Returns the permuted copies and the permutation."""
    rng = np.random.default_rng(seed)
    perm = np.tile(np.arange(valid.shape[1]), (len(valid), 1))
    for i, n in enumerate(valid.sum(1)):
        perm[i, :n] = rng.permutation(n)
    return {k: np.take_along_axis(v, perm, 1) for k, v in arrays.items()}, perm


def chance_hit1(mask):
    """Expected Hit@1 of a ranker that ignores the spectrum, within the cells of `mask`."""
    return 1 / np.maximum(mask.sum(1), 1)
