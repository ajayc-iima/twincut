"""Candidate lists for the GLACIER comparison (results/validation_extensions_plan.json).

Writes data/glacier/val_top32_cells.npz (lists A = MIST top 32, B = all outer-fold stage-1 top 32) and
data/glacier/val_extra.jsonl, the cells of A or B without a stored GLACIER score, up to 16 per row.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import read_smiles  # noqa: E402

D = paths.data() / "glacier"


def main():
    split = Split("val")
    with np.load(paths.data() / "scores/val.npz") as z:
        s = sum(fusion.standardise(z[k], split.valid)[0] for k in ("mist_balanced", "mist_whiten"))
    A = fusion.shortlist(np.where(split.valid, s, -np.inf).astype(np.float64)) & split.valid
    with np.load(paths.data() / "scores/val_fold_plan.npz") as p:
        B = np.any([fusion.shortlist(x.astype(np.float64)) for x in p["scores"]], 0) & split.valid
    np.savez_compressed(D / "val_top32_cells.npz", A=A, B=B)
    stored, peaks = np.zeros_like(A), []
    for i, line in enumerate((D / "val_top16.jsonl").open(encoding="utf8")):
        r = json.loads(line)
        stored[i, r["cols"]] = True
        peaks.append({k: r[k] for k in ("identifier", "precursor_mz", "adduct", "instrument", "collision_energy", "mzs", "intensities")})
    extra = (A | B) & ~stored
    ids = np.unique(split.pool[extra])
    smiles = dict(zip(ids.tolist(), read_smiles(split.molecules, ids)))
    row, keys = 0, set()
    with (D / "val_extra.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for i in range(len(extra)):
            cols = np.flatnonzero(extra[i]).tolist()
            p = peaks[i]
            for k in range(0, len(cols), 16):
                c = cols[k:k + 16]
                f.write(json.dumps(dict(row=row, query=i, **p, cols=c, smiles=[smiles[int(split.pool[i, x])] for x in c])) + "\n")
                row += 1
            energies = [p["collision_energy"]] if p["collision_energy"] is not None else [20, 40, 60]
            keys.update((int(split.pool[i, x]), p["adduct"], p["instrument"], e) for x in cols for e in energies)
    print("rows", row, "cells A", A.sum(), "B", B.sum(), "new cells", extra.sum(), "predictions", len(keys))


if __name__ == "__main__":
    main()
