"""Molecule-grouped evaluation of the complete two-stage cascade."""
import numpy as np

from . import fusion


def stage1_plan(d):
    """Fit preprocessing and stage 1 using only each outer fold's training rows."""
    keys, y, sodium = d["keys"], d["labels"], d["sodium"]
    b, w, f = (d[k] for k in ("mist_balanced", "mist_whiten", "forward1"))
    valid = np.isfinite(b)
    folds = fusion.folds(keys)
    fold_ids = np.empty(len(keys), dtype=np.int8)
    scores = np.empty((len(folds), *valid.shape), dtype=np.float32)
    for i, fold in enumerate(folds):
        held = np.isin(keys, fold)
        fold_ids[held] = i
        X_train, floors = fusion.features(b[~held], w[~held], f[~held], valid[~held])
        weights = fusion.fit(X_train, valid[~held], y[~held], sodium[~held], keys[~held])
        X, _ = fusion.features(b, w, f, valid, floors)
        scores[i] = fusion.score(X, valid, sodium, weights)
    return fold_ids, scores


def stage2_oof(d, fold_ids, shortlists, forward, channels=(0, 1, 2), shared=False):
    """Use only outer-training labels and shortlists from that fold's stage 1."""
    y, keys = d["labels"], d["keys"]
    sodium = np.zeros_like(d["sodium"]) if shared else d["sodium"]
    b, w = d["mist_balanced"], d["mist_whiten"]
    final = np.full(y.shape, -np.inf)
    for i, top in enumerate(shortlists):
        held = fold_ids == i
        train = ~held & (top & y).any(1)
        X, floors = fusion.features(b[train], w[train], forward[train], top[train])
        weights = fusion.fit(X[..., channels], top[train], y[train], sodium[train], keys[train])
        X, _ = fusion.features(b[held], w[held], forward[held], top[held], floors)
        final[held] = fusion.score(X[..., channels], top[held], sodium[held], weights)
    return final
