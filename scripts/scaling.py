"""Data scaling of the forward model (validation only).

The single-bond model (seed 1051, same recipe) is retrained on a random 12.5%, 25% and 50% of the training molecules
(panels), scored on every validation list, and evaluated alone and inside the 6-weight stage 1 (out of fold). The 100%
point is the released seed-1051 model. Writes models/scaling/*.pt (not tracked) and results/scaling.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, model as M, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary  # noqa: E402
from twoexpert.train import train  # noqa: E402

FRACTIONS = (.125, .25, .5)
SUBSET_SEED = 7


def subset(bundle, frac):
    pso, pco = bundle["panel_spec_off"], bundle["panel_cand_off"]
    n = len(pso) - 1
    keep = np.sort(np.random.default_rng(SUBSET_SEED).permutation(n)[:int(round(frac * n))])
    b = dict(bundle)
    b["panel_spec"] = np.concatenate([bundle["panel_spec"][pso[i]:pso[i + 1]] for i in keep])
    b["panel_cand"] = np.concatenate([bundle["panel_cand"][pco[i]:pco[i + 1]] for i in keep])
    b["panel_spec_off"] = np.r_[0, np.cumsum(pso[keep + 1] - pso[keep])]
    b["panel_cand_off"] = np.r_[0, np.cumsum(pco[keep + 1] - pco[keep])]
    return b, len(keep)


def score_val(model, split, lib, obs):
    spec, col = np.nonzero(split.valid)
    mol = lib.index(split.pool[spec, col])
    basis, terms = M.export_basis(model, lib)
    out = np.full(split.valid.shape, -np.inf, np.float32)
    out[spec, col] = M.score_single_bond(spec, mol, split.conditions, obs, lib, basis, terms)
    return out


def main():
    import torch
    torch.set_num_threads(4)
    rt = np.load(paths.MODELS / "rate_table.npz")
    bundle = dict(np.load(paths.data() / "training/bundle.npz"))
    tlib = BondLibrary(paths.data() / "libraries/train/bonds")
    split = Split("val")
    vlib = BondLibrary(paths.data() / "libraries/val/bonds")
    obs = split.observations()
    d = dict(np.load(paths.data() / "scores/val.npz"))
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    valid = split.valid
    out_dir = paths.MODELS / "scaling"
    out_dir.mkdir(exist_ok=True)
    forwards = {1.0: d["forward1_seed1051"]}
    panels = {1.0: len(bundle["panel_spec_off"]) - 1}
    for frac in FRACTIONS:
        b, npan = subset(bundle, frac)
        panels[frac] = npan
        path = out_dir / f"single_bond_seed1051_frac{frac}.pt"
        if path.exists():
            m = M.load(path, rt, 1051, False)
        else:
            m = train(b, tlib, None, rt, 1051, path)
            m.eval()
        cache = paths.data() / f"scores/val_scaling_{frac}.npy"
        if cache.exists():
            forwards[frac] = np.load(cache)
        else:
            forwards[frac] = score_val(m, split, vlib, obs)
            np.save(cache, forwards[frac])
    rec = {}
    for frac in sorted(forwards):
        f = forwards[frac]
        X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], f, valid)
        s = fusion.out_of_fold(X.astype(np.float32), valid, y, sodium, keys)
        rec[f"{frac:g}"] = dict(training_molecules=int(panels[frac]),
                               forward_alone=float(metrics.hit1(np.where(valid, f, -np.inf), y).mean()),
                               stage1_oof=float(metrics.hit1(s, y).mean()))
    (paths.RESULTS / "scaling.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
