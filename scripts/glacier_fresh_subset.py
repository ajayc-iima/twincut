"""Seeded molecule subset of fresh GNPS for GLACIER on CPU (fallback in results/glacier_external_plan.json).

  python scripts/glacier_fresh_subset.py 500

Molecules (connectivity blocks of the primary fresh GNPS spectra) are permuted with numpy default_rng(2616) and the
first N are kept with all their spectra. Writes data/glacier/gnps_fresh_subset<N>_top32.jsonl, the rows of
data/glacier/gnps_fresh_top32.jsonl whose query belongs to a kept molecule. No label is read beyond the molecule key.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402


def main():
    n = int(sys.argv[1])
    with np.load(paths.data() / "scores/gnps_fresh.npz") as z:
        keys, primary = z["keys"], z["primary"]
    molecules = np.unique(keys[primary])
    kept = set(np.random.default_rng(2616).permutation(molecules)[:n].tolist())
    queries = {i for i, k in enumerate(keys) if primary[i] and k in kept}
    src = paths.data() / "glacier/gnps_fresh_top32.jsonl"
    dst = paths.data() / f"glacier/gnps_fresh_subset{n}_top32.jsonl"
    rows = 0
    with src.open(encoding="utf8") as f, dst.open("w", encoding="utf8", newline="\n") as g:
        for line in f:
            if json.loads(line)["query"] in queries:
                g.write(line)
                rows += 1
    print(f"{len(kept)} molecules, {len(queries)} spectra, {rows} rows -> {dst}")


if __name__ == "__main__":
    main()
