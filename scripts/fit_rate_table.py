"""Fit the kind-level cleavage rate table (3 seeds) on MassSpecGym training spectra -> models/rate_table.npz.

The forward model is initialised from this table. Pass --out to write elsewhere (the shipped table is the one the
released forward models were trained from)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths, ratetable  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary  # noqa: E402
from twoexpert.panels import training_panels  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=paths.MODELS / "rate_table.npz")
    a = ap.parse_args()
    split = Split("train")
    lib = BondLibrary(paths.data() / "libraries/train/bonds")
    tables = ratetable.fit(training_panels(split, lib), ratetable.merged_library(lib), split.conditions,
                           split.observations())
    np.savez(a.out, **{f"{k}_{s}": v for s, d in tables.items() for k, v in d.items()})
    print("written", a.out)
