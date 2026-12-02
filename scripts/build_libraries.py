"""Fragment-hypothesis libraries for the candidate structures of a split (data/libraries/<split>/).

  python scripts/build_libraries.py train            # single-bond library of training targets and rivals (RDKit)
  python scripts/build_libraries.py train --two-bond # two-bond tokens for all of them (numba)
  python scripts/build_libraries.py val              # single-bond library of every validation candidate
  python scripts/build_libraries.py val --two-bond   # two-bond tokens for all fold and control shortlists
                                                     #   (inputs written by scripts/shortlist.py)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402
from twoexpert.data import split_by_name  # noqa: E402
from twoexpert.library import BondLibrary, build_bond_library, build_pair_library, read_smiles  # noqa: E402
from twoexpert.panels import training_molecules  # noqa: E402
from twoexpert import fusion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--two-bond", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = paths.data() / "libraries" / a.split
    if not a.two_bond:
        if a.split == "train":
            src = paths.data() / "massspecgym"
            ids, smiles_path = training_molecules(src), src / "molecules.jsonl"
        else:
            s = split_by_name(a.split)
            ids, smiles_path = s.list_molecules(), s.molecules
        build_bond_library(ids, read_smiles(smiles_path, ids), root / "bonds", a.workers)
        print(a.split, len(ids), "molecules")
        return
    lib = BondLibrary(root / "bonds")
    molecules = None
    if a.split != "train":
        s = split_by_name(a.split)
        top = np.load(paths.data() / f"scores/{a.split}_shortlist.npy")
        if a.split == "val":
            with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
                for scores in plan["scores"]:
                    top |= fusion.shortlist(scores.astype(np.float64))
        molecules = np.unique(s.pool[top])
    build_pair_library(lib, root / "pairs", molecules)
    print(a.split, "two-bond tokens for", len(lib.ids) if molecules is None else len(molecules), "molecules")


if __name__ == "__main__":
    main()
