"""Acquire a second, ten-fragment transformer view of the same measured spectrum.

Keep the precursor and high-intensity anchor fragments. Fill a second view with
observed, formula-compatible ions absent from the released compact transformer input.
Every assignment depends only on the measured peaks, precursor formula and adduct.
"""
import argparse
import csv
import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from mist_rerank import load_model
from round3_geometry import ROOT, WORK, PAPER, CACHE

OUT = WORK / "views8"
# In the element order of the released model. Most abundant isotope masses (Da).
MASS = np.array([12., 1.007825032, 74.9215965, 11.0093054, 78.9183371,
                 34.96885268, 58.933195, 18.99840322, 55.9349375, 126.904473,
                 38.96370668, 14.003074, 22.98976928, 15.99491462, 30.97376163,
                 31.972071, 79.9165213, 27.97692653])
VALENCE = np.array([2, -1, 0, 0, -1, -1, 0, -1, 0, -1, 0, 1, 0, 0, 1, 0, 0, 0])
ADDUCT = MASS[[1, 12]] - .00054858


def file(name):
    return np.load(CACHE / (name + ".npy"), mmap_mode="r")


def heavy_formulas(root):
    heavy = np.flatnonzero((root > 0) & (np.arange(18) != 1))
    counts = np.indices(tuple((root[heavy] + 1).tolist()), dtype=np.int16).reshape(len(heavy), -1).T
    formulas = np.zeros((len(counts), 18), dtype=np.int16)
    formulas[:, heavy] = counts
    hydrogen_limit = np.minimum(2 + formulas @ VALENCE, int(root[1]))
    keep = hydrogen_limit >= 0
    return formulas[keep], formulas[keep] @ MASS, hydrogen_limit[keep]


def assign(masses, root, ion):
    heavy, neutral, max_h = heavy_formulas(root)
    out = np.full((len(masses), 18), -1, dtype=np.int16)
    # Keep large precursors bounded in memory while testing every admissible formula.
    step = max(1, min(64, 220000 // len(heavy)))
    for j in range(0, len(masses), step):
        mz = masses[j:j + step]
        target = mz[:, None] - ADDUCT[ion] - neutral
        hydrogen = np.clip(np.rint(target / MASS[1]), 0, max_h)
        errors = np.abs(target - hydrogen * MASS[1])
        row = np.arange(len(mz))
        best = errors.argmin(1)
        ok = errors[row, best] < np.maximum(200., mz) * 20e-6
        vec = heavy[best].copy()
        vec[:, 1] = hydrogen[row, best]
        out[j + row[ok]] = vec[ok]
    return out


def read_compact(split):
    src = "test" if split == "paper" else split
    part = WORK / "data/compact/msg" / src / "part_00000"
    arrays = {name: np.load(part / (name + ".npy"), mmap_mode="r") for name in
              ("names", "form_vec", "intens", "peak_type", "lengths", "ion_vec", "instruments")}
    lookup = {n.split("_collision")[0]: i for i, n in enumerate(arrays["names"])}
    with (CACHE / "metadata.tsv").open(encoding="utf8") as handle:
        order = np.array([lookup[r["identifier"]] for r in csv.DictReader(handle, delimiter="\t")
                          if r["fold"] == src])
    rows = np.flatnonzero(file("folds") == (1 if split == "val" else 2))
    assert len(rows) == len(np.unique(order)) == len(lookup)
    arr = {k: v[order].copy() for k, v in arrays.items() if k != "names"}
    return arr, order, rows


def build(split):
    arr, order, rows = read_compact(split)
    cls = arr["lengths"].astype(int) - 1
    ii = np.arange(len(rows))
    assert (arr["peak_type"][ii, cls] == 3).all()
    roots = arr["form_vec"][ii, cls]
    ions = arr["ion_vec"][ii, cls]
    groups = {}
    for i in ii:
        groups.setdefault((roots[i].tobytes(), int(ions[i])), []).append(i)
    peaks = file("peaks")
    additions = np.zeros(len(rows), np.uint8)
    for (_, ion), indices in groups.items():
        p = peaks[rows[indices]]
        mz = p[:, 1:, 0]
        valid = (p[:, 1:, 1] > 0) & (mz < p[:, :1, 0] - 1.5)
        values, inverse = np.unique(mz[valid], return_inverse=True)
        assigned = assign(values, roots[indices[0]], ion)
        formula = np.full((*mz.shape, 18), -1, np.int16)
        formula[valid] = assigned[inverse]
        for j, i in enumerate(indices):
            old = int(cls[i])
            current = set(v.tobytes() for v in arr["form_vec"][i, :old])
            candidates = []
            for k in np.argsort(-p[j, 1:, 1], kind="stable"):
                vec = formula[j, k]
                key = vec.tobytes()
                if vec[0] < 0 or key in current:
                    continue
                current.add(key)
                candidates.append((vec, float(p[j, 1 + k, 1])))
                if len(candidates) == 6:
                    break
            if not candidates:
                continue
            retain = min(old, 10 - len(candidates))
            end = retain + len(candidates)
            for offset, (vec, intensity) in enumerate(candidates, retain):
                arr["form_vec"][i, offset] = vec
                arr["intens"][i, offset] = intensity
                arr["ion_vec"][i, offset] = ion
                arr["peak_type"][i, offset] = 0
            arr["form_vec"][i, end] = roots[i]
            arr["intens"][i, end] = 1.
            arr["ion_vec"][i, end] = ion
            arr["peak_type"][i, end] = 3
            arr["lengths"][i] = end + 1
            additions[i] = len(candidates)
    np.savez(OUT/split/"inputs.npz", **arr, additions=additions, order=order)
    print(split, "augmented queries", int((additions > 0).sum()), "additional assignments",
          int(additions.sum()), flush=True)


@torch.inference_mode()
def predict(split, only_null=False):
    src = "test" if split == "paper" else split
    d = OUT / split
    if only_null:
        arr, arr_order, _ = read_compact(split)
        arr["order"] = arr_order
    else:
        with np.load(d / "inputs.npz") as fd:
            arr = dict(fd)
    ordinary = np.load(WORK / f"mist_v2_{src}_prob.npy", mmap_mode="r")
    net = load_model()
    if not only_null:
        out = np.lib.format.open_memmap(d/"view.npy", "w+", dtype=np.float32, shape=ordinary.shape)
        for start in range(0, len(out), 128):
            sl = slice(start, start+128)
            out[sl] = ordinary[arr["order"][sl]]
    columns = dict(form_vec="form_vec", intens="intens", ion_vec="ion_vec", types="peak_type",
                   num_peaks="lengths", instruments="instruments")
    for name in (("null",) if only_null else ("view", "null")):
        if name == "view":
            ids = np.flatnonzero(arr["additions"])
            inverse = None
        else:
            cls = arr["lengths"].astype(int)-1
            row = np.arange(len(cls))
            for k in ("form_vec", "intens", "ion_vec", "peak_type"):
                arr[k][:, 0] = arr[k][row, cls]
            arr["lengths"][:] = 1
            null_input = np.column_stack((arr["form_vec"][:, 0], arr["ion_vec"][:, 0], arr["instruments"]))
            _, ids, inverse = np.unique(null_input, axis=0, return_index=True, return_inverse=True)
            null = np.empty((len(ids), ordinary.shape[1]), dtype=np.float32)
        for start in range(0, len(ids), 48):
            ix = ids[start:start + 48]
            length = int(arr["lengths"][ix].max())
            b = {}
            for key, source in columns.items():
                v = arr[source][ix]
                if v.ndim >= 2:
                    v = v[:, :length]
                b[key] = torch.from_numpy(v).to(torch.float32 if key in ("form_vec","intens") else torch.long)
            p = net(b)[0].numpy()
            assert np.isfinite(p).all()
            if name == "view":
                out[ix] = p
            else:
                null[start:start + len(ix)] = p
        if inverse is not None:
            np.savez(d / "null.npz", p=null, index=inverse, order=arr["order"])
    if not only_null:
        out.flush()


def score(split, only_contrast=False):
    src = "test" if split == "paper" else split
    d = OUT / split
    if split == "val":
        rows = np.flatnonzero(file("folds") == 1)
        q = file("query_ids")[rows]
        offsets = file("candidate_offsets")
        allids = file("candidate_indices")
        packed = file("fingerprints_packed")
        groups = {}
        for i, qi in enumerate(q):
            groups.setdefault(qi, []).append(i)
        entries = ((ix, allids[offsets[qi]:offsets[qi+1]]) for qi, ix in groups.items())
    else:
        pool = np.load(PAPER / "pool.npy", mmap_mode="r")
        packed = np.load(PAPER / "fp.npy", mmap_mode="r")
        groups = {}
        for i, row in enumerate(pool):
            groups.setdefault(row.tobytes(), []).append(i)
        entries = ((ix, pool[ix[0], pool[ix[0]] >= 0]) for ix in groups.values())
    ordinary = np.load(WORK / f"mist_v2_{src}_prob.npy", mmap_mode="r")
    with np.load(d/"null.npz") as fd:
        null, inverse = fd["p"], fd["index"]
        if only_contrast:
            order = fd["order"]
    if not only_contrast:
        with np.load(d/"inputs.npz") as fd:
            order, extra = fd["order"], fd["additions"]
        view = np.load(d/"view.npy", mmap_mode="r")
    names = ("fragment_delta",) if only_contrast else ("view_delta", "fragment_delta", "null_only")
    scores = {n: np.full((len(order),256), -np.inf, np.float32) for n in names}
    for ix, ids in entries:
        unique, back = np.unique(packed[ids],axis=0,return_inverse=True)
        dense = np.unpackbits(unique,axis=1).astype(np.float32)
        mean = dense.mean(0)
        bits = (mean > 0) & (mean < 1)
        f = mean[bits]
        scale = (.04 + f * (1-f)) ** (-.25)
        x = (dense[:,bits] - f) * scale
        gram = x @ x.T
        system = gram.copy()
        system.flat[::len(gram)+1] += max(1., .65 * np.trace(gram) / len(gram))
        cf = cho_factor(system,check_finite=False)
        norm = cho_solve(cf,gram,check_finite=False).diagonal().clip(0)
        p = ordinary[order[ix]][:,bits]
        root = null[inverse[ix]][:,bits]
        signals = (p-root,) if only_contrast else (view[ix][:,bits]-p, p-root, root-f)
        for n, pred in zip(names, signals):
            proj = cho_solve(cf, ((pred*scale) @ x.T).T,check_finite=False).T
            scores[n][ix,:len(ids)] = (proj / np.sqrt(.015 + norm))[:,back]
    if not only_contrast:
        assert np.all(scores["view_delta"][extra == 0][np.isfinite(scores["view_delta"][extra == 0])] == 0)
    for n, s in scores.items():
        np.save(d / (n+".npy"),s)
    print(split, "completed candidate comparison", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "paper"])
    p.add_argument("stage", choices=["all", "build", "predict", "score","contrast"], default="all", nargs="?")
    args = p.parse_args()
    torch.set_num_threads(2)
    (OUT / args.split).mkdir(exist_ok=True, parents=True)
    if args.stage == "contrast":
        predict(args.split, only_null=True)
        score(args.split, only_contrast=True)
    for fn in (build, predict, score):
        if args.stage in ("all", fn.__name__):
            fn(args.split)
