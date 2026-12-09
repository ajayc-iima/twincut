"""Label-free evidence gate for the single-bond graph-cut channel.

Each candidate is marked as covering the spectrum when at least one strong measured peak
falls within three Gaussian bandwidths of one of its graph-cut path masses. The gate uses
no labels. Its weight per (peak-count tier, top-candidate coverage) cell is chosen on
training folds of the validation split.
"""
import argparse
import json
import os

# Must precede the numba import: host-CPU codegen aborts LLVM on this Windows ARM64 machine.
# Matches graph_cut_likelihood.py, so the gate compiles exactly like the existing scoring.
os.environ.setdefault("NUMBA_CPU_NAME", "generic")

import numpy as np
from numba import njit

from graph_cut_likelihood import (GRID, ION, OUT, RESULTS, SEEDS, Library, incumbent, interval, lower,
                                  measurements)
from round8_evaluate import ROOT, WORK, digest, load, normalized, official, tied
from likelihood8 import load_data

GATE = WORK / "graph_cut_gate10"
REPORT = RESULTS / "graph_cut_gate_validation.json"
EXACT = RESULTS / "graph_cut_gate_exact.json"


@njit
def coverage(ix, mols, top, offsets, mass, c, precursor, centers, sd, weights):
    out = np.zeros((len(ix), 2), np.float32)
    for row in range(len(ix)):
        r = ix[row]
        threshold = .1*weights[r].max()**2
        total = 0
        best = 0
        for j in range(len(mols)):
            m = mols[j]
            lo = offsets[m]
            hi = lower(mass, lo, offsets[m+1], precursor[r]-1.5-ION[c[r]//10])
            flag = 0
            if lo != hi:
                for p in range(centers.shape[1]):
                    if not weights[r, p]:
                        break
                    if weights[r, p]**2 < threshold:
                        continue
                    center = centers[r, p]
                    entry = lower(mass, lo, hi, center-3*sd[r, p])
                    if entry < hi and mass[entry] <= center+3*sd[r, p]:
                        flag = 1
                        break
            total += flag
            if j == top[row]:
                best = flag
        out[row, 0] = best
        out[row, 1] = total / len(mols)
    return out


def features(split):
    GATE.mkdir(parents=True, exist_ok=True)
    _, _, valid, _ = load(split)
    _, entries, *_ = load_data(split)
    lib = Library(split)
    rows, *obs = measurements(split)
    assert len(rows) == len(valid)
    base = incumbent(split, valid)
    top = np.where(valid, base, -np.inf).argmax(1)
    cov = np.zeros((len(valid), 2), np.float32)
    seen = 0
    for ix, ids in entries:
        ix = np.asarray(ix)
        cov[ix] = coverage(ix, lib.index(ids), top[ix], lib.offsets, lib.mass, *obs)
        seen += len(ix)
    assert seen == len(valid)
    path = GATE / f"{split}_features.npz"
    np.savez(path, top_covers=cov[:, 0], frac_cover=cov[:, 1], peaks=(obs[4] > 0).sum(1), condition=obs[0])
    print(split, "top_covers.mean", float(cov[:, 0].mean()), "frac_cover.mean", float(cov[:, 1].mean()),
          "peaks.max", int((obs[4] > 0).sum(1).max()), "rows", len(valid), flush=True)
    print("sha256", digest(path), flush=True)


def cells(f):
    peaks = f["peaks"]
    tier = np.where(peaks <= 2, 0, np.where(peaks <= 10, 1, 2))
    return (2*tier + (f["top_covers"] > 0)).astype(int)


def macro_mean(x, groups):
    _, inv = np.unique(groups, return_inverse=True)
    return float((np.bincount(inv, weights=x)/np.bincount(inv)).mean())


def validate():
    _, y, valid, keys = load("val")
    first = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    base = incumbent("val", valid)
    d, _ = normalized(OUT/"val.npy", valid, first["floor"])
    hits = np.stack([tied(base+w*d, y) for w in GRID])
    fallback = GRID.index(first["weight"])
    ung = hits[fallback]
    assert abs(ung.mean()-first["grouped_top1"]) < 1e-9
    f = np.load(GATE/"val_features.npz")
    cell = cells(f)
    assert len(cell) == len(y)

    def pick(mask):
        return fallback if not mask.any() else int(hits[:, mask].mean(1).argmax())

    oof_index = np.empty(len(y), int)
    for fold in np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3):
        held = np.isin(keys, fold)
        table = np.array([pick(~held & (cell == c)) for c in range(6)])
        oof_index[held] = table[cell[held]]
    oof = hits[oof_index, np.arange(len(y))]

    full = [pick(cell == c) for c in range(6)]
    cell_stats = {}
    for c in range(6):
        m = cell == c
        if m.any():
            cell_stats[str(c)] = dict(n=int(m.sum()), weight=float(GRID[full[c]]),
                                      baseline=float(hits[0, m].mean()), ungated=float(ung[m].mean()),
                                      oof=float(oof[m].mean()))
        else:
            cell_stats[str(c)] = dict(n=0, weight=float(GRID[full[c]]))

    gain = oof - ung
    gain_inc = oof - hits[0]
    record = dict(
        spectra=len(y), candidates=int(valid.sum()), grid=list(GRID), fallback_weight=float(first["weight"]),
        floor=first["floor"], cell_weights=[float(GRID[j]) for j in full], cells=cell_stats,
        incumbent_top1=float(hits[0].mean()), ungated_top1=float(ung.mean()), oof_top1=float(oof.mean()),
        gain_vs_ungated=float(gain.mean()), gain_vs_ungated_95=interval(gain, keys),
        gain_vs_ungated_macro=macro_mean(gain, keys), gain_vs_ungated_macro_95=interval(gain, keys, True),
        gain_vs_incumbent=float(gain_inc.mean()), gain_vs_incumbent_95=interval(gain_inc, keys),
        features_sha256=digest(GATE/"val_features.npz"), graph_sha256=digest(OUT/"val.npy"),
        sha256={str(s): digest(ROOT/f"references/graph_cut_{s}.pt") for s in SEEDS},
    )
    record["adopt"] = bool(gain.mean() >= .002 and record["gain_vs_ungated_95"][0] > 0
                           and record["gain_vs_ungated_macro"] > 0)
    REPORT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


def paper():
    rec = json.loads(REPORT.read_text())
    if not rec["adopt"]:
        raise RuntimeError("Label-free gate not adopted; paper stage refused.")
    assert all(digest(ROOT/f"references/graph_cut_{s}.pt") == rec["sha256"][str(s)] for s in SEEDS)
    assert digest(OUT/"val.npy") == rec["graph_sha256"]
    assert digest(GATE/"val_features.npz") == rec["features_sha256"]
    _, y, valid, _ = load("paper")
    base = incumbent("paper", valid)
    assert official(base, y, valid).sum(0).tolist() == [11288, 14656, 15721]
    d, _ = normalized(OUT/"paper.npy", valid, rec["floor"])
    f = np.load(GATE/"paper_features.npz")
    cell = cells(f)
    W = np.asarray(rec["cell_weights"], np.float32)[cell]
    ungated = official(base+np.float32(rec["fallback_weight"])*d, y, valid)
    gated = official(base+W[:, None]*d, y, valid)
    out = dict(ungated_counts=ungated.sum(0).tolist(), gated_counts=gated.sum(0).tolist(),
               ungated_metrics=ungated.mean(0).tolist(), gated_metrics=gated.mean(0).tolist(),
               cell_weights=rec["cell_weights"], cell_counts=np.bincount(cell, minlength=6).tolist())
    EXACT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["features-val", "validate", "features-paper", "paper"])
    action = parser.parse_args().stage
    {"features-val": lambda: features("val"), "validate": validate,
     "features-paper": lambda: features("paper"), "paper": paper}[action]()
