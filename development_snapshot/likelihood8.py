"""Learn a sparse structure-to-MIST response on paired training spectra.

A ridge map anchored on the identity predicts a spectrum encoder's soft fingerprint
from a candidate's binary bits. Compare the observation to these response prototypes
within the frozen ranker's shortlists, using a shrinkage inverse and a Gaussian
distance. Each query is scored independently; identical fingerprints receive the
same correction. Molecule-held-out validation chooses the residual scoring rule.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
OUT = WORK / "likelihood8"
CHANNELS = ("inverse", "distance", "cosine")
WEIGHTS = (0., .25, .5, 1., 2., 4.)
SHORTLIST = 32


def fit_response():
    with np.load(WORK / "round3/bitcal3/training_predictions.npz") as f:
        rows, targets = f["rows"], np.sqrt(f["predictions"])
    assert (np.load(CACHE / "folds.npy")[rows] == 0).all()
    q = np.load(CACHE / "query_ids.npy")[rows]
    ids = np.load(CACHE / "query_molecule_indices.npy")[q]
    packed = np.load(CACHE / "fingerprints_packed.npy", mmap_mode="r")
    x = np.unpackbits(packed[ids], axis=1).astype("f")
    mx = x.mean(0)
    my = targets.mean(0)
    x -= mx
    targets -= my
    # Shared prior on diagonal pulls unobserved rare bits toward their direct response.
    xt = csr_matrix(np.unpackbits(packed[ids], axis=1).T, dtype="float32")
    gram = np.asarray(xt @ x)
    xty = np.asarray(xt @ targets)
    diagonal = np.clip((xty.diagonal() + 3.) / (gram.diagonal() + 5.), .05, 1.)
    ridge = 16.
    gram.flat[::1+len(gram)] += ridge
    xty.flat[::1+len(gram)] += ridge * diagonal
    weights = cho_solve(cho_factor(gram, check_finite=False), xty, check_finite=False)
    # Keep the strongest outgoing cross-responses and the self bit. This caps
    # prediction variance for rare substructures and enables sparse projection.
    mask = np.argpartition(abs(weights), -16, axis=1)[:, -16:]
    sparse = np.zeros_like(weights)
    np.put_along_axis(sparse, mask, np.take_along_axis(weights, mask, axis=1), axis=1)
    np.fill_diagonal(sparse, weights.diagonal())
    offset = my - mx @ sparse
    # Residual scale represents calibration error of the encoder on real training spectra.
    predicted = (xt.T @ sparse) + offset
    noise = np.sqrt(np.mean((targets + my - predicted)**2, axis=0) + .0064)
    np.savez_compressed(OUT / "response.npz", weights=sparse, offset=offset, scale=noise)
    print("trained response on", len(rows), "training molecules", flush=True)


def load_data(fold):
    split = "val" if fold == "val" else "test"
    with np.load(ROOT / f"results/mist_v2_cosine_full_{split}.scores.npz") as f:
        q, count = f["query_ids"], f["counts"]
    if fold == "val":
        ids = np.load(CACHE / "candidate_indices.npy", mmap_mode="r")
        offsets = np.load(CACHE / "candidate_offsets.npy")
        packed = np.load(CACHE / "fingerprints_packed.npy", mmap_mode="r")
        groups = {}
        for i, qi in enumerate(q):
            groups.setdefault(qi, []).append(i)
        entries = ((ix, ids[offsets[qi]:offsets[qi+1]]) for qi, ix in groups.items())
    else:
        paper = WORK / "paper_table3"
        pool = np.load(paper / "pool.npy", mmap_mode="r")
        count = np.load(paper / "counts.npy")
        packed = np.load(paper / "fp.npy", mmap_mode="r")
        groups = {}
        for i, n in enumerate(count):
            groups.setdefault(pool[i, :n].tobytes(), []).append(i)
        entries = ((ix, pool[ix[0], :count[ix[0]]]) for ix in groups.values())
    base = np.load(WORK / f"round6/{fold}/round4.npy", mmap_mode="r")
    p = np.load(WORK / f"mist_v2_{split}_prob.npy", mmap_mode="r")
    names = np.load(WORK / f"data/compact/msg/{split}/part_00000/names.npy")
    lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}
    with (CACHE / "metadata.tsv").open(encoding="utf-8") as f:
        order = np.array([lookup[r["identifier"]] for r in csv.DictReader(f, delimiter="\t") if r["fold"] == split])
    assert len(np.unique(order)) == len(p) == len(base)
    return packed, entries, base, p, order, len(groups)


def rerank_gram(gram, dot):
    size = len(dot)
    if size == 1:
        return [np.zeros(1)] * len(CHANNELS)
    column_mean = gram.mean(0)
    centered = gram - column_mean[:, None] - column_mean + column_mean.mean()
    projected = dot - dot.mean() - column_mean + column_mean.mean()
    ridge = max(1., .25 * centered.trace() / size)
    system = centered.copy()
    system.flat[::size+1] += ridge
    cf = cho_factor(system, check_finite=False)
    u = cho_solve(cf, projected, check_finite=False)
    variance = np.diag(cho_solve(cf, centered, check_finite=False)).clip(0)
    inverse = u / np.sqrt(variance + .02)
    distance = 2. * dot - gram.diagonal()
    cosine = dot / np.sqrt(gram.diagonal().clip(1e-6))
    return [((v-v.mean()) / max(v.std(), 1e-6)).clip(-5, 5) for v in (inverse, distance, cosine)]


def generate(fold):
    packed, entries, base, p, order, total = load_data(fold)
    with np.load(OUT / "response.npz") as f:
        weights = csr_matrix(f["weights"] / np.sqrt(f["scale"]))
        offset = f["offset"] / np.sqrt(f["scale"])
        scale = np.sqrt(f["scale"])
    scores = {k: np.zeros(base.shape, dtype="float32") for k in CHANNELS}
    for j, (ix, candidates) in enumerate(entries):
        n = len(candidates)
        b = base[ix, :n]
        threshold = np.partition(b, max(n - SHORTLIST, 0), axis=1)[:, max(n - SHORTLIST, 0)]
        top = b >= threshold[:, None]
        selected = np.flatnonzero(top.any(0))
        unique, inv = np.unique(packed[candidates[selected]], axis=0, return_inverse=True)
        x = csr_matrix(np.unpackbits(unique, axis=1), dtype="float32")
        # Bias shared by all molecules can be subtracted from the observation.
        prototypes = x @ weights
        gram = (prototypes @ prototypes.T).toarray().astype("float64")
        query = np.sqrt(p[order[ix]]) / scale - offset
        dot = np.asarray(prototypes @ query.T, dtype="float64").T
        for row, i in enumerate(ix):
            valid = top[row, selected]
            cols = selected[valid]
            indices, back = np.unique(inv[valid], return_inverse=True)
            channels = rerank_gram(gram[np.ix_(indices, indices)], dot[row, indices])
            for key, v in zip(CHANNELS, channels):
                scores[key][i, cols] = v[back]
        if (j+1) % 800 == 0:
            print(fold, j+1, total, flush=True)
    for key, array in scores.items():
        np.save(OUT / f"{fold}_{key}.npy", array)


def select():
    with np.load(ROOT / "results/mist_v2_cosine_full_val.scores.npz") as f:
        y, q = f["labels"], f["query_ids"]
    base = np.load(WORK / "round6/val/round4.npy")
    keys = np.load(CACHE / "inchikeys.npy", mmap_mode="r")[np.load(CACHE / "query_molecule_indices.npy")[q]]
    _, group = np.unique(keys, return_inverse=True)
    foldset = np.array_split(np.random.default_rng(337).permutation(np.unique(group)), 3)
    configs, hits = [], []
    for key in CHANNELS:
        values = np.load(OUT / f"val_{key}.npy")
        for weight in WEIGHTS:
            if not weight and configs:
                continue
            scores = base + weight * values
            tied = scores == scores.max(1)[:, None]
            hits.append(((tied & y).sum(1) / tied.sum(1)))
            configs.append((key, weight))
    h = np.stack(hits)
    oof = np.zeros(len(y))
    fold_stats = []
    for folds in foldset:
        valid = np.isin(group, folds)
        winner = h[:, ~valid].mean(1).argmax()
        oof[valid] = h[winner, valid]
        fold_stats.append(dict(choice=configs[winner], baseline=float(h[0, valid].mean()), new=float(oof[valid].mean())))
    final = configs[h.mean(1).argmax()]
    summary = dict(folds=fold_stats, grouped_validation=float(oof.mean()), baseline=float(h[0].mean()), chosen=final,
                   validation={str(c): float(v) for c, v in zip(configs, h.mean(1))})
    (OUT / "freeze.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "val", "select", "paper"))
    command = parser.parse_args().command
    OUT.mkdir(exist_ok=True)
    if command == "fit":
        fit_response()
    elif command == "select":
        select()
    else:
        if command == "paper" and not (OUT / "freeze.json").exists():
            raise RuntimeError("Select on validation before scoring the paper pool.")
        generate(command)
