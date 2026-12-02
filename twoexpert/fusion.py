"""Listwise linear fusion of the two experts, and the two-stage cascade.

Stage 1 scores the full candidate list with three channels: MIST balanced and MIST whitened similarity (each
standardised within the list) and the raw single-bond forward log-likelihood. Its top 32 candidates go to stage 2,
which re-scores them with the same two MIST channels (standardised within the 32) and the raw two-bond forward
log-likelihood. Each stage has one weight vector per ion type ([M+H]+, [M+Na]+): 2 x 3 + 2 x 3 = 12 weights.

All arrays have shape [spectra, 256]; cells outside a list are -inf in score arrays and False in masks.
"""
import numpy as np

L2 = 1e-3
ITERATIONS = 200
SHORTLIST = 32
FOLD_SEED = 337
SHORTLIST_NOISE_SEED = 1502


def standardise(scores, mask, floor=None):
    """Centre each list, divide by its RMS (never below `floor`) and clip to +-6. Returns (array, floor).

    With floor=None the floor is fitted: half the median list RMS (at least 1e-4). Arithmetic is float32."""
    a = np.where(mask, scores, 0.).astype(np.float32)
    count = mask.sum(1, keepdims=True)
    mean = a.sum(1, keepdims=True, dtype=np.float64) / count
    a -= mean.astype(np.float32)
    a[~mask] = 0
    scale = np.sqrt(np.einsum("ij,ij->i", a, a)[:, None] / count)
    if floor is None:
        nonzero = scale[scale > 1e-6]
        floor = max(1e-4, float(np.median(nonzero)) * .5) if len(nonzero) else 1e-4
    np.divide(a, scale.clip(floor).astype(np.float32), out=a)
    return a.clip(-6., 6.), floor


def features(mist_balanced, mist_whiten, forward, mask, floors=None):
    """[spectra, 256, 3] design array: standardised MIST balanced, standardised MIST whiten, raw forward score."""
    b, fb = standardise(mist_balanced, mask, None if floors is None else floors[0])
    w, fw = standardise(mist_whiten, mask, None if floors is None else floors[1])
    f = np.where(mask, np.asarray(forward, np.float64), 0.)
    return np.stack([b, w, f], -1), [fb, fw]


def fit(X, mask, labels, sodium, keys, l2=L2, iterations=ITERATIONS):
    """Listwise softmax over each candidate list, one weight vector per ion type.

    Spectra are weighted so that a molecule with many spectra counts as at most five. Full-batch L-BFGS from 0.1."""
    import torch
    torch.manual_seed(1051)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    w = (np.minimum(cnt, 5) / cnt)[inv]
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32))
    mt = torch.from_numpy(mask)
    target = torch.from_numpy(labels.argmax(1))
    ion = torch.from_numpy(sodium.astype(np.int64))
    weight = torch.from_numpy(w / w.sum()).float()
    W = torch.full((2, X.shape[-1]), .1, requires_grad=True)
    opt = torch.optim.LBFGS([W], max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = torch.einsum("nkc,nc->nk", Xt, W[ion]).masked_fill(~mt, -1e9)
        loss = (torch.nn.functional.cross_entropy(s, target, reduction="none") * weight).sum() + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy()


def score(X, mask, sodium, W):
    return np.where(mask, np.einsum("nkc,nc->nk", X, np.asarray(W)[sodium.astype(int)]), -np.inf)


def folds(keys, n=3, seed=FOLD_SEED):
    """Molecule-grouped folds: lists of InChIKey blocks."""
    return np.array_split(np.random.default_rng(seed).permutation(np.unique(keys)), n)


def out_of_fold(X, mask, labels, sodium, keys):
    """Scores where every spectrum is scored by a head fitted on the other two molecule folds."""
    s = np.full(mask.shape, -np.inf)
    for fold in folds(keys):
        held = np.isin(keys, fold)
        W = fit(X[~held], mask[~held], labels[~held], sodium[~held], keys[~held])
        s[held] = score(X[held], mask[held], sodium[held], W)
    return s


def shortlist(scores, k=SHORTLIST):
    """Mask of each list's k best candidates. Exact ties are broken by a fixed 1e-6 noise draw, so the choice does
    not depend on candidate order in a systematic way."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    noise = np.random.default_rng(SHORTLIST_NOISE_SEED).random(scores.shape) * 1e-6
    order = np.argsort(-(np.where(np.isfinite(scores), scores, -np.inf) + noise), axis=1)[:, :k]
    keep = np.take_along_axis(np.isfinite(scores), order, 1)
    mask = np.zeros(scores.shape, bool)
    np.put_along_axis(mask, order, keep, axis=1)
    return mask


def apply_frozen(model, mist_balanced, mist_whiten, forward1, sodium, valid, forward2_fn):
    """Run the frozen cascade on a new query set.

    model: dict with stage1 {weights, floors} and stage2 {weights, floors} (models/fusion.json).
    forward2_fn(shortlist_mask) -> raw two-bond forward scores on the shortlisted cells (-inf elsewhere).
    Returns (stage-1 scores, shortlist mask, two-bond scores, final scores)."""
    X1, _ = features(mist_balanced, mist_whiten, forward1, valid, model["stage1"]["floors"])
    s1 = score(X1.astype(np.float64), valid, sodium, model["stage1"]["weights"])
    top = shortlist(s1)
    f2 = forward2_fn(top)
    assert np.array_equal(np.isfinite(f2), top)
    X2, _ = features(mist_balanced, mist_whiten, f2, top, model["stage2"]["floors"])
    return s1, top, f2, score(X2.astype(np.float64), top, sodium, model["stage2"]["weights"])
