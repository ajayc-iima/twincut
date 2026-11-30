"""Validation-only checks requested in review. Writes results/review_checks.json.

1. Rate-table-only forward models (per-bond corrections u = v = 0): single-bond alone and in stage 1; two-bond alone
   on the shortlist and in the cascade.
2. Data scaling with the kind-level rate table refitted within each training fraction (seed 1051).
3. MIST balanced, whitened and cosine scored alone on full validation lists.
4. End-to-end spectrum swap: stage 1 also reads the donor spectrum (both experts), frozen stage-1 weights.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import controls, fusion, metrics, mist, model as M, paths, ratetable  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402
from twoexpert.panels import training_panels  # noqa: E402
from twoexpert.train import train  # noqa: E402
from scaling import FRACTIONS, SUBSET_SEED, score_val, subset  # noqa: E402

OUT = paths.RESULTS / "review_checks.json"


def stage1_oof(d, forward, valid):
    X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], forward, valid)
    return metrics.hit1(fusion.out_of_fold(X.astype(np.float32), valid, d["labels"], d["sodium"], d["keys"]), d["labels"])


def cascade_oof(d, f2, top):
    y = d["labels"]
    inside = (top & y).any(1)
    X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], f2, top)
    X = X.astype(np.float32)
    s = np.full(top.shape, -np.inf)
    s[inside] = fusion.out_of_fold(X[inside], top[inside], y[inside], d["sodium"][inside], d["keys"][inside])
    return np.where(inside, metrics.hit1(s, y), 0.)


def main():
    import torch
    torch.set_num_threads(6)
    rec = json.loads(OUT.read_text()) if OUT.exists() else {}
    split = Split("val")
    obs = split.observations()
    valid = split.valid
    d = dict(np.load(paths.data() / "scores/val.npz"))
    y, keys = d["labels"], d["keys"]
    vlib = BondLibrary(paths.data() / "libraries/val/bonds")
    rt = np.load(paths.MODELS / "rate_table.npz")
    top = np.isfinite(d["forward2"])

    if "mist_alone" not in rec:
        rec["mist_alone"] = {k: float(metrics.hit1(np.where(valid, d[k], -np.inf), y).mean())
                             for k in ("mist_cosine", "mist_balanced", "mist_whiten")}

    if "rate_table_only" not in rec:
        m1 = M.build(rt["logbase_1051"], rt["bglogit_1051"], False).eval()   # u = 0 at initialisation
        f1 = score_val(m1, split, vlib, obs)
        m2 = M.build(rt["logbase_1051"], rt["bglogit_1051"], True).eval()    # u = v = 0
        pl = PairLibrary(paths.data() / "libraries/val/pairs")
        spec, col = np.nonzero(top)
        s2 = M.score_bundle([m2], pair_bundle(spec, vlib.index(split.pool[spec, col]), split.conditions, obs, vlib, pl), vlib, pl)
        f2 = np.full(top.shape, -np.inf, np.float32); f2[spec, col] = s2
        inside = (top & y).any(1)
        ref1 = d["forward1_seed1051"]
        rec["rate_table_only"] = dict(
            single_bond_alone=float(metrics.hit1(np.where(valid, f1, -np.inf), y).mean()),
            single_bond_trained_alone_seed1051=float(metrics.hit1(np.where(valid, ref1, -np.inf), y).mean()),
            stage1_with_rate_table_only=float(stage1_oof(d, f1, valid).mean()),
            stage1_with_trained_seed1051=float(stage1_oof(d, ref1, valid).mean()),
            two_bond_alone_in_shortlist=float(np.where(inside, metrics.hit1(np.where(top, f2, -np.inf), y), 0.).mean()),
            two_bond_trained_alone_in_shortlist=float(np.where(inside, metrics.hit1(np.where(top, d["forward2"], -np.inf), y), 0.).mean()),
            cascade_with_rate_table_only_two_bond=float(cascade_oof(d, f2, top).mean()))
        OUT.write_text(json.dumps(rec, indent=1))

    if "scaling_refit_rate_table" not in rec:
        tsplit = Split("train")
        tlib = BondLibrary(paths.data() / "libraries/train/bonds")
        panels = training_panels(tsplit, tlib)
        merged = ratetable.merged_library(tlib)
        bundle = dict(np.load(paths.data() / "training/bundle.npz"))
        out = {}
        for frac in FRACTIONS + (1.0,):
            n = len(panels)
            keep = np.sort(np.random.default_rng(SUBSET_SEED).permutation(n)[:int(round(frac * n))])
            table = ratetable.fit([panels[i] for i in keep], merged, tsplit.conditions, tsplit.observations(), seeds=(1051,))[1051]
            rt_f = {"logbase_1051": table["logbase"], "bglogit_1051": table["bglogit"]}
            m0 = M.build(table["logbase"], table["bglogit"], False).eval()
            f0 = score_val(m0, split, vlib, obs)
            if frac < 1.0:
                b, _ = subset(bundle, frac)
            else:
                b = bundle
            path = paths.MODELS / "scaling" / f"single_bond_seed1051_frac{frac}_owntable.pt"
            path.parent.mkdir(exist_ok=True)
            m = M.load(path, rt_f, 1051, False) if path.exists() else train(b, tlib, None, rt_f, 1051, path).eval()
            f = score_val(m, split, vlib, obs)
            out[f"{frac:g}"] = dict(training_molecules=int(len(keep)),
                                    rate_table_only_alone=float(metrics.hit1(np.where(valid, f0, -np.inf), y).mean()),
                                    rate_table_only_stage1=float(stage1_oof(d, f0, valid).mean()),
                                    forward_alone=float(metrics.hit1(np.where(valid, f, -np.inf), y).mean()),
                                    stage1_oof=float(stage1_oof(d, f, valid).mean()))
            rec["scaling_refit_rate_table"] = out
            OUT.write_text(json.dumps(rec, indent=1))
            print(frac, out[f"{frac:g}"], flush=True)

    if "end_to_end_swap_stage1" not in rec:
        model = json.loads((paths.MODELS / "fusion.json").read_text())
        donor = controls.swap_donors(keys, d["sodium"], obs[0])
        obs_d = (obs[0],) + tuple(x[donor] for x in obs[1:])
        f1s = np.zeros(valid.shape)
        for seed in (1051, 1052, 1053):
            f1s += score_val(M.load(paths.MODELS / f"forward_single_bond_seed{seed}.pt", rt, seed, False), split, vlib, obs_d)
        f1s = np.where(valid, f1s / 3, -np.inf)
        prob = np.load(paths.data() / "mist/val_posterior.npy", mmap_mode="r")
        sw = mist.score_split(split, np.asarray(prob[donor]))

        def s1(b, w, f):
            X, _ = fusion.features(b, w, f, valid, model["stage1"]["floors"])
            return metrics.hit1(fusion.score(X.astype(np.float64), valid, d["sodium"], model["stage1"]["weights"]), y)
        rec["end_to_end_swap_stage1"] = dict(
            note="frozen stage-1 weights (in sample on validation); full lists; donor = same ion type, nearest precursor, other molecule",
            matched=float(s1(d["mist_balanced"], d["mist_whiten"], d["forward1"]).mean()),
            both_donor=float(s1(sw["mist_balanced"], sw["mist_whiten"], f1s).mean()),
            forward_donor_only=float(s1(d["mist_balanced"], d["mist_whiten"], f1s).mean()),
            mist_donor_only=float(s1(sw["mist_balanced"], sw["mist_whiten"], d["forward1"]).mean()),
            random=float((1 / valid.sum(1)).mean()))
        OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
