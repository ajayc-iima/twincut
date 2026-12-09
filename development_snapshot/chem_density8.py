"""Estimate a structure prior from fingerprint environment co-occurrence in train lists.

Half of the unique training molecules estimate joint environment frequencies. A supervised
tree model on the other half learns which frequency summaries and bits predict reference
structures, using negatives sampled from the same training query. Scores depend only on
the candidate fingerprint. Validation molecules choose the additive retrieval weight.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ.setdefault("NUMBA_CPU_NAME", "generic")

import numpy as np
from numba import njit
from scipy import sparse
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
OUT = WORK / "density8"
SEED = 811
BATCH = 4096


def load(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r")


@njit
def count_pairs(rows, indptr, counts):
    for start, end in zip(indptr[:-1], indptr[1:]):
        for a in range(start, end):
            i = rows[a]
            for b in range(a, end):
                counts[i, rows[b]] += 1


def unpack(packed):
    return sparse.csr_matrix(np.unpackbits(packed, axis=1), dtype=np.float32)


def train_groups():
    folds = load(CACHE, "folds")
    query = np.unique(load(CACHE, "query_ids")[folds == 0])
    qmol = load(CACHE, "query_molecule_indices")
    keys = load(CACHE, "inchikeys")
    ids = load(CACHE, "candidate_indices")
    pos = load(CACHE, "candidate_positive")
    offsets = load(CACHE, "candidate_offsets")
    _, first = np.unique(keys[qmol[query]], return_index=True)
    rng = np.random.default_rng(SEED)
    groups = []
    for q in rng.permutation(query[first]):
        a, b = offsets[q:q + 2]
        pool = ids[a:b]
        positives = pos[a:b]
        if len(pool) > 1:
            assert positives.sum() == 1
            negatives = pool[~positives]
            groups.append((pool[positives][0], rng.choice(negatives, 8, replace=len(negatives) < 8)))
    return groups


def sample_arrays(groups):
    pos, neg = zip(*groups)
    return np.array(pos, np.int32), np.concatenate(neg)


def reference(packed, ids):
    counts = np.zeros((4096, 4096), dtype=np.int32)
    for batch in np.array_split(np.sort(ids), max(1, len(ids) // BATCH)):
        rows = unpack(packed[batch])
        count_pairs(rows.indices, rows.indptr, counts)
    return counts


@njit
def describe(indices, indptr, enrich, support, neg_support):
    features = np.zeros((len(indptr) - 1, 18), np.float32)
    for row in range(len(features)):
        start, end = indptr[row:row + 2]
        n = end - start
        features[row, 0] = n
        single_sum = single_sq = 0.
        n_absent = n_unusual = npos = nneg = 0
        evidence = evidence_sq = positive_counts = negative_counts = 0.
        weakest = np.full(n, 20., dtype=np.float32)
        strongest = np.full(n, -20., dtype=np.float32)
        average = np.zeros(n, dtype=np.float32)
        for a in range(n):
            i = indices[start + a]
            s = enrich[i, i]
            single_sum += s
            single_sq += s*s
            for b in range(a + 1, n):
                j = indices[start + b]
                s = enrich[i, j]
                p, d = support[i, j], neg_support[i, j]
                n_absent += p == 0
                n_unusual += p == 0 and d >= 4
                npos += s > 1
                nneg += s < -1
                evidence += s
                evidence_sq += s*s
                positive_counts += p
                negative_counts += d
                weakest[a] = min(weakest[a], s)
                weakest[b] = min(weakest[b], s)
                strongest[a] = max(strongest[a], s)
                strongest[b] = max(strongest[b], s)
                average[a] += s
                average[b] += s
        pairs = max(1, n * (n - 1) // 2)
        features[row, 1] = single_sum / max(n,1)
        features[row, 2] = single_sq / max(n,1)
        features[row, 3] = n_absent / pairs
        features[row, 4] = n_unusual / pairs
        features[row, 5] = npos / pairs
        features[row, 6] = nneg / pairs
        features[row, 7] = evidence / pairs
        features[row, 8] = evidence_sq / pairs
        features[row, 9] = positive_counts / pairs
        features[row, 10] = negative_counts / pairs
        if n > 1:
            features[row, 11] = weakest.min()
            features[row, 12] = weakest.mean()
            features[row, 13] = strongest.max()
            features[row, 14] = strongest.mean()
            features[row, 15] = average.min() / (n-1)
            features[row, 16] = average.max() / (n-1)
            features[row, 17] = np.sqrt((average*average).mean()) / (n-1)
    return features


def design(packed, reference_counts):
    positive, negative, signal = reference_counts
    bits = unpack(packed)
    density = describe(bits.indices, bits.indptr, signal, positive, negative)
    return sparse.hstack([bits, sparse.csr_matrix(density)], format="csr")


def read_reference():
    positive = load(OUT, "positive")
    negative = load(OUT, "negative")
    signal = np.log((positive.astype(np.float32) + .65) / (negative.astype(np.float32) / 8 + .65))
    return positive, negative, signal


def train():
    packed = load(CACHE, "fingerprints_packed")
    groups = train_groups()
    mid = len(groups) // 2
    for name, ids in zip(("positive", "negative"), sample_arrays(groups[:mid])):
        np.save(OUT / (name + ".npy"), reference(packed, ids))
    print("reference structures", mid, flush=True)
    counts = read_reference()
    positive, negative = sample_arrays(groups[mid:])
    ids = np.r_[positive, negative]
    target = np.arange(len(ids)) < len(positive)
    order = np.argsort(ids)
    blocks = [design(packed[ids[b]], counts) for b in np.array_split(order, max(1, len(order) // BATCH))]
    x = sparse.vstack(blocks, format="csr")
    settings = dict(objective="binary:logistic", max_depth=6, eta=.13, min_child_weight=12,
                    subsample=.86, colsample_bytree=.65, tree_method="hist", nthread=2,
                    seed=SEED, scale_pos_weight=5, reg_lambda=8)
    model = xgb.train(settings, xgb.DMatrix(x, label=target[order], nthread=2), num_boost_round=230)
    model.save_model(OUT / "model.ubj")
    (OUT / "train.json").write_text(json.dumps(dict(seed=SEED, reference=mid,
        fit_positives=len(positive), fit_negatives=len(negative), rounds=230, settings=settings), indent=2))
    print("fitted classifier", flush=True)


def fold_data(split):
    if split == "paper":
        folder = WORK / "paper_table3"
        return load(folder, "fp"), load(folder, "pool")
    with np.load(ROOT / "results/mist_v2_cosine_full_val.scores.npz") as f:
        queries = f["query_ids"]
    pool = np.full((len(queries), 256), -1, np.int32)
    ids = load(CACHE, "candidate_indices")
    offsets = load(CACHE, "candidate_offsets")
    for i, q in enumerate(queries):
        a, b = offsets[q:q + 2]
        pool[i, :b-a] = ids[a:b]
    return load(CACHE, "fingerprints_packed"), pool


def predict(split):
    packed, pool = fold_data(split)
    ids = np.unique(pool[pool >= 0])
    lookup = np.full(len(packed), -np.inf, dtype=np.float32)
    model = xgb.Booster(params={"nthread": 2})
    model.load_model(OUT / "model.ubj")
    counts = read_reference()
    for i in range(0, len(ids), BATCH):
        mol = ids[i:i + BATCH]
        lookup[mol] = model.inplace_predict(design(packed[mol], counts), predict_type="margin")
    scores = np.where(pool >= 0, lookup[pool], -np.inf)
    assert np.isfinite(scores[pool >= 0]).all()
    np.save(OUT / (split + ".npy"), scores)
    print(split, len(ids), "unique structures scored", flush=True)


def top1(matrix, labels):
    top = matrix == matrix.max(1)[:, None]
    return (top & labels).sum(1) / top.sum(1)


def innovation(split, folder):
    """Remove variation already explained by the incumbent's two structural priors."""
    scores = load(folder, split)
    mask = np.isfinite(scores)
    count = mask.sum(1)
    if split == "val":
        with np.load(ROOT / "results/structure_prior_v2_full_val.scores.npz") as data:
            prior = data["scores"]
        norm = np.load(ROOT / "cache_norm/norm_val.npy")
    else:
        prior = load(WORK / "paper_table3", "structure_prior_v2")
        from gemini_prior4 import paper_norm
        norm = paper_norm()

    def center(values):
        mean = np.where(mask, values, 0).sum(1, dtype=np.float64) / count
        return np.where(mask, values - mean[:, None], 0).astype(np.float32)

    def normalize(values):
        centered = center(values)
        scale = np.sqrt((centered*centered).sum(1) / count).clip(.001)
        return (centered / scale[:, None]).astype(np.float32)

    a, b, new = normalize(prior), normalize(norm), center(scores)
    # Solve a small ridge regression independently on the valid candidates of each list.
    aa = (a*a).sum(1) + .05 * count
    bb = (b*b).sum(1) + .05 * count
    ab = (a*b).sum(1)
    av, bv = (a*new).sum(1), (b*new).sum(1)
    determinant = aa*bb - ab*ab
    u = (av*bb - bv*ab) / determinant
    v = (bv*aa - av*ab) / determinant
    residual = (new - u[:,None]*a - v[:,None]*b).astype(np.float32)
    np.save(folder / (split + "_residual.npy"), np.where(mask, residual, -np.inf))


def validation(folder=OUT, suffix=""):
    scores = load(folder, "val" + suffix)
    base = load(WORK / "round6/val", "round4")
    with np.load(ROOT / "results/mist_v2_cosine_full_val.scores.npz") as d:
        labels, q = d["labels"], d["query_ids"]
    keys = load(CACHE, "inchikeys")[load(CACHE, "query_molecule_indices")[q]]
    groups = np.random.default_rng(337).permutation(np.unique(keys))
    grid = [0., .125, .25, .5, 1., 2.]
    curves = np.stack([top1(base if w == 0 else base + w * scores, labels) for w in grid])
    oof = np.empty(len(labels), np.float32)
    ws = []
    for holdout in np.array_split(groups, 3):
        valid = np.isin(keys, holdout)
        best = curves[:, ~valid].mean(1).argmax()
        ws.append(grid[best])
        oof[valid] = curves[best, valid]
    record = dict(grid=grid, uniform=curves.mean(1).tolist(), structure_only=top1(scores, labels).mean(),
                  grouped_weights=ws, group_oof=float(oof.mean()), chosen=grid[curves.mean(1).argmax()],
                  seed=SEED, model_sha256=hashlib.sha256((OUT / "model.ubj").read_bytes()).hexdigest())
    (folder / ("freeze" + suffix + ".json")).write_text(json.dumps(record, indent=2))
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "val", "paper", "select", "develop", "residual"])
    parser.add_argument("--motifs", action="store_true")
    parser.add_argument("--split", choices=["val", "paper"], default="val")
    args = parser.parse_args()
    mode = args.mode
    OUT.mkdir(parents=True, exist_ok=True)
    if mode in ("train", "develop"):
        train()
    if mode in ("val", "develop"):
        predict("val")
    if mode in ("select", "develop"):
        validation()
    if mode == "paper":
        assert (OUT / "freeze.json").is_file()
        predict("paper")
    if mode == "residual":
        folder = OUT / "motifs" if args.motifs else OUT
        innovation(args.split, folder)
        if args.split == "val":
            validation(folder, "_residual")
