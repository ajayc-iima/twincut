"""Forward-model scores for a split.

  python scripts/score_forward.py val              # single-bond model, 3 seeds averaged, every candidate -> forward1
  python scripts/score_forward.py val --two-bond   # two-bond model on the stage-1 shortlist only     -> forward2
  python scripts/score_forward.py val --two-bond --swap   # control: each list scored against a donor spectrum
The two-bond step needs data/scores/<split>_shortlist.npy (scripts/shortlist.py) and the two-bond tokens of the
shortlisted molecules (scripts/build_libraries.py <split> --two-bond).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import model as M, paths  # noqa: E402
from twoexpert.data import split_by_name, update_scores  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.controls import swap_donors  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402

SEEDS = (1051, 1052, 1053)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--two-bond", action="store_true")
    ap.add_argument("--swap", action="store_true", help="score against swap donors (twoexpert.controls)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    split = split_by_name(a.split)
    obs = split.observations()
    root = paths.data() / "libraries" / a.split
    lib = BondLibrary(root / "bonds")
    rt = np.load(paths.MODELS / "rate_table.npz")
    if a.two_bond:
        top = np.load(paths.data() / f"scores/{a.split}_shortlist.npy")
        spec, col = np.nonzero(top)
        mol = lib.index(split.pool[spec, col])
        pl = PairLibrary(root / "pairs")
        m = M.load(paths.MODELS / "forward_two_bond_seed1051.pt", rt, 1051, True)
        if a.swap:  # the donor's peaks; the recipient keeps its list, precursor and acquisition condition
            donor = swap_donors(split.keys, split.sodium, obs[0])
            obs = (obs[0],) + tuple(x[donor] for x in obs[1:])
        s = M.score_bundle([m], pair_bundle(spec, mol, split.conditions, obs, lib, pl), lib, pl)
        out = np.full(top.shape, -np.inf, np.float32)
        out[spec, col] = s
        update_scores(a.split, **{"forward2_swap" if a.swap else "forward2": out})
        return
    spec, col = np.nonzero(split.valid)
    mol = lib.index(split.pool[spec, col])
    total = np.zeros(len(spec))
    for seed in SEEDS:
        m = M.load(paths.MODELS / f"forward_single_bond_seed{seed}.pt", rt, seed, False)
        basis, terms = M.export_basis(m, lib)
        total += M.score_single_bond(spec, mol, split.conditions, obs, lib, basis, terms)
    out = np.full(split.valid.shape, -np.inf, np.float32)
    out[spec, col] = (total / len(SEEDS)).astype(np.float32)
    update_scores(a.split, forward1=out)


if __name__ == "__main__":
    main()
