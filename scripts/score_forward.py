"""Forward-model scores for a split.

  python scripts/score_forward.py val              # single-bond model, 3 seeds averaged, every candidate -> forward1
  python scripts/score_forward.py val --two-bond   # two-bond model on the stage-1 shortlist only     -> forward2
  python scripts/score_forward.py val --two-bond --swap   # control: each list scored against a donor spectrum
The two-bond step needs data/scores/<split>_shortlist.npy (scripts/shortlist.py) and the two-bond tokens of the
shortlisted molecules (scripts/build_libraries.py <split> --two-bond).
On validation it also scores the union of the outer-fold shortlists and saves these scores as forward2_cv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, model as M, paths  # noqa: E402
from twoexpert.data import split_by_name, update_scores  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.controls import swap_donors  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402

SEEDS = (1051, 1052, 1053)


def score_two_bond(m, split, obs, lib, pairs, needed, out, chunk):
    spec, col = np.nonzero(needed & ~np.isfinite(out))
    mol = lib.index(split.pool[spec, col])
    for start in range(0, len(spec), chunk):
        batch = slice(start, start + chunk)
        bundle = pair_bundle(spec[batch], mol[batch], split.conditions, obs, lib, pairs)
        out[spec[batch], col[batch]] = M.score_bundle([m], bundle, lib, pairs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--two-bond", action="store_true")
    ap.add_argument("--swap", action="store_true", help="score against swap donors (twoexpert.controls)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=8192, help="maximum pairs per two-bond match table")
    ap.add_argument("--reuse-released-validation-scores", action="store_true",
                    help="reuse matching cells from the released validation forward2 array")
    a = ap.parse_args()
    if a.chunk < 1:
        ap.error("--chunk must be positive")
    if a.reuse_released_validation_scores and (a.split != "val" or not a.two_bond or a.swap):
        ap.error("--reuse-released-validation-scores requires val --two-bond")
    import torch
    torch.set_num_threads(a.threads)
    split = split_by_name(a.split)
    obs = split.observations()
    root = paths.data() / "libraries" / a.split
    lib = BondLibrary(root / "bonds")
    rt = np.load(paths.MODELS / "rate_table.npz")
    if a.two_bond:
        top = np.load(paths.data() / f"scores/{a.split}_shortlist.npy")
        needed = top.copy()
        if a.split == "val" and not a.swap:
            with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
                for scores in plan["scores"]:
                    needed |= fusion.shortlist(scores.astype(np.float64))
        pl = PairLibrary(root / "pairs")
        m = M.load(paths.MODELS / "forward_two_bond_seed1051.pt", rt, 1051, True)
        if a.swap:  # the donor's peaks; the recipient keeps its list, precursor and acquisition condition
            donor = swap_donors(split.keys, split.sodium, obs[0])
            obs = (obs[0],) + tuple(x[donor] for x in obs[1:])
        out = np.full(top.shape, -np.inf, np.float32)
        if a.split == "val" and not a.swap and a.reuse_released_validation_scores:
            with np.load(paths.data() / "scores/val.npz") as existing:
                out = np.where(needed, existing["forward2"], -np.inf)
        score_two_bond(m, split, obs, lib, pl, needed, out, a.chunk)
        arrays = {"forward2_swap" if a.swap else "forward2": np.where(top, out, -np.inf)}
        if a.split == "val" and not a.swap:
            arrays["forward2_cv"] = out
        update_scores(a.split, **arrays)
        return
    spec, col = np.nonzero(split.valid)
    mol = lib.index(split.pool[spec, col])
    total = np.zeros(len(spec))
    arrays = {}
    for seed in SEEDS:
        m = M.load(paths.MODELS / f"forward_single_bond_seed{seed}.pt", rt, seed, False)
        basis, terms = M.export_basis(m, lib)
        scores = M.score_single_bond(spec, mol, split.conditions, obs, lib, basis, terms)
        total += scores
        if a.split == "val" and seed == 1051:
            single = np.full(split.valid.shape, -np.inf, np.float32)
            single[spec, col] = scores
            arrays["forward1_seed1051"] = single
    out = np.full(split.valid.shape, -np.inf, np.float32)
    out[spec, col] = (total / len(SEEDS)).astype(np.float32)
    update_scores(a.split, forward1=out, **arrays)


if __name__ == "__main__":
    main()
