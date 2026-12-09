"""GLACIER inputs for TwinCut's stored stage-1 shortlists on the external cohorts (referee report M1).

  python scripts/glacier_external_lists.py massbank gnps_fresh [gnps]

Writes data/glacier/<name>_top32.jsonl: one row per (query, up to 16 shortlisted columns), in the format read by
glacier_channel.py (identifier, precursor_mz, adduct, instrument, collision_energy, mzs, intensities, cols, smiles).
The shortlist is the set of cells with a stored two-cut score, i.e. the frozen stage-1 top 32. No label is read.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402


def main():
    out_dir = paths.data() / "glacier"
    for name in sys.argv[1:]:
        with np.load(paths.data() / f"scores/{name}.npz") as z:
            top = np.isfinite(z["forward2"])
        rows, keys = 0, set()
        with open(paths.data() / f"queries/{name}.jsonl", encoding="utf8") as src, \
                (out_dir / f"{name}_top32.jsonl").open("w", encoding="utf8", newline="\n") as dst:
            for i, line in enumerate(src):
                q = json.loads(line)
                cols = np.flatnonzero(top[i]).tolist()
                assert max(cols) < len(q["smiles"])
                base = {k: q[k] for k in ("identifier", "precursor_mz", "adduct", "instrument", "collision_energy",
                                          "mzs", "intensities")}
                for k in range(0, len(cols), 16):
                    c = cols[k:k + 16]
                    dst.write(json.dumps(dict(row=rows, query=i, **base, cols=c, smiles=[q["smiles"][x] for x in c])) + "\n")
                    rows += 1
                energies = [q["collision_energy"]] if q["collision_energy"] is not None else [20, 40, 60]
                keys.update((q["smiles"][x], q["adduct"], q["instrument"], e) for x in cols for e in energies)
        print(name, "rows", rows, "cells", int(top.sum()), "predictions (upper bound before canonicalisation)", len(keys))


if __name__ == "__main__":
    main()
