"""Learn a benchmark-library prior using permutation-invariant candidate-neighborhood features."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
OUT = WORK / "density8/neighbors"


def read(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r")


def features(packed):
    # Evaluate all reductions in canonical fingerprint order. Identical fingerprints
    # have identical rows, so their relative tie order cannot convey information.
    rows = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    order = np.argsort(rows, kind="stable")
    packed = packed[order]
    n = len(packed)
    bits = np.unpackbits(packed, axis=1)
    bits = bits[:, bits.any(axis=0)].astype(np.float32)
    present = bits.sum(0)
    cardinality = bits.sum(1).clip(1)
    both = bits @ bits.T
    tanimoto = both / (cardinality[:,None] + cardinality - both).clip(1)
    coverage = both / cardinality[:,None]
    cols = [np.full(n, np.log1p(n)), cardinality, cardinality / cardinality.mean()]
    # Leave the molecule itself out for each comparison. For a singleton the result cannot affect retrieval.
    if n > 1:
        other = ~np.eye(n, dtype=bool)
    else:
        other = np.ones((1,1), dtype=bool)
    for measure in (tanimoto, coverage, coverage.T.copy()):
        pair = measure[other].reshape(n, -1)
        pair.sort(axis=1)
        count = pair.shape[1]
        for frac in (0, .1, .25, .5, .75, .9, .98, 1.):
            cols.append(pair[:, round(frac*(count-1))])
        for k in (3, 10):
            cols.append(pair[:,-min(count,k):].mean(1))
        cols.extend((pair.mean(1), pair.std(1)))
    for f in (.01, .03, .1, .25, .5, .75, .9, .99):
        cols.append(bits[:, present <= max(1,f*n)].sum(1) / cardinality)
    cols.extend([(tanimoto >= x).sum(1)/n for x in (.25,.5,.75,.9,.9999)])
    x = np.column_stack(cols).astype(np.float64)
    # Relative features capture how unusual a candidate's environment is for this formula.
    centered = x[:,1:] - x[:,1:].mean(0)
    result = np.column_stack([x, centered / centered.std(0).clip(.0001)]).astype(np.float32)
    restored = np.empty_like(result)
    restored[order] = result
    return restored


def train():
    rng = np.random.default_rng(825)
    packed = read(CACHE, "fingerprints_packed")
    q = np.unique(read(CACHE,"query_ids")[read(CACHE,"folds")==0])
    _, keep = np.unique(read(CACHE,"inchikeys")[read(CACHE,"query_molecule_indices")[q]],return_index=True)
    q = rng.permutation(q[keep])[:4000]
    pool = read(CACHE,"candidate_indices")
    pos = read(CACHE,"candidate_positive")
    offsets = read(CACHE,"candidate_offsets")
    design, y, weights = [], [], []
    for step, query in enumerate(q):
        lo, hi = offsets[query:query+2]
        if hi-lo<2:
            continue
        label = pos[lo:hi]
        neg = np.flatnonzero(~label)
        k = min(40, len(neg))
        indices = np.r_[np.flatnonzero(label), rng.choice(neg, size=k, replace=False)]
        feat = features(packed[pool[lo:hi]])
        design.append(feat[indices])
        y.append(label[indices])
        weights.append(np.where(label[indices], 20, 20/k))
        if step % 1000 == 0:
            print("train pools", step, flush=True)
    design, y, weights = map(np.concatenate,(design,y,weights))
    trainset = xgb.DMatrix(design, label=y, weight=weights, nthread=1)
    model = xgb.train(dict(objective="binary:logistic",max_depth=4,eta=.08,min_child_weight=35,
                           subsample=.85,colsample_bytree=.75,reg_lambda=10,tree_method="hist",
                           nthread=1,seed=825),trainset,num_boost_round=170)
    model.save_model(OUT/"model.ubj")


def score(split):
    from chem_density8 import fold_data
    if split == "paper":
        assert (OUT/"freeze.json").is_file()
    packed, pool = fold_data(split)
    groups = {}
    for i,row in enumerate(pool):
        groups.setdefault(row.tobytes(), []).append(i)
    model = xgb.Booster(params={"nthread":1})
    model.load_model(OUT/"model.ubj")
    dest = np.full(pool.shape, -np.inf, dtype=np.float32)
    for step, rows in enumerate(groups.values()):
        ids = pool[rows[0]]
        ids = ids[ids>=0]
        feat = features(packed[ids])
        if step % 100 == 0:
            perm = np.random.default_rng(826 + step).permutation(len(ids))
            np.testing.assert_array_equal(feat[perm], features(packed[ids[perm]]))
        dest[rows,:len(ids)] = model.inplace_predict(feat,predict_type="margin")
        if step % 1000 == 0:
            print(split, "pools", step, "of", len(groups), flush=True)
    np.save(OUT/(split+".npy"), dest)


def select():
    from chem_density8 import top1
    with np.load(ROOT/"results/mist_v2_cosine_full_val.scores.npz") as data:
        y, q = data["labels"], data["query_ids"]
    keys = read(CACHE,"inchikeys")[read(CACHE,"query_molecule_indices")[q]]
    base = read(WORK/"round6/val","round4")
    scores = read(OUT, "val")
    grid = [0.,.125,.25,.5,1.,2.]
    hit = np.stack([top1(base if w==0 else base + w*scores, y) for w in grid])
    best = grid[hit.mean(1).argmax()]
    group_folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    oof = np.empty(len(y))
    weights = []
    for holdout in group_folds:
        valid = np.isin(keys,holdout)
        choice = hit[:,~valid].mean(1).argmax()
        oof[valid] = hit[choice,valid]
        weights.append(grid[choice])
    result = dict(grid=grid,validation=hit.mean(1).tolist(),chosen=best,grouped_weights=weights,
                  grouped_oof=oof.mean(),structure_only=top1(scores,y).mean())
    (OUT/"freeze.json").write_text(json.dumps(result,indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","val","select","develop","paper"])
    mode = parser.parse_args().mode
    OUT.mkdir(parents=True,exist_ok=True)
    if mode in ("train","develop"):
        train()
    if mode in ("val","develop"):
        score("val")
    if mode in ("select","develop"):
        select()
    if mode == "paper":
        score("paper")
