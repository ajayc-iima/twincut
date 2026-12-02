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
from twoexpert.panels import training_panels  # noqa: E402
from twoexpert.train import train  # noqa: E402
from scaling import FRACTIONS, SUBSET_SEED, score_val, subset  # noqa: E402
from score_forward import score_two_bond  # noqa: E402
from twoexpert.validation import stage2_oof  # noqa: E402

OUT = paths.RESULTS / "review_checks.json"


def stage1_oof(d, forward, valid):
    X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], forward, valid)
    return metrics.hit1(fusion.out_of_fold(X.astype(np.float32), valid, d["labels"], d["sodium"], d["keys"]), d["labels"])


def check_two_bond_variants(d, split, lib, rt, rec):
    with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
        fold_ids = plan["fold_ids"]
        shortlists = np.array([fusion.shortlist(s.astype(np.float64)) for s in plan["scores"]])
    rows = np.arange(len(fold_ids))
    top = shortlists[fold_ids, rows]
    needed = shortlists.any(0)
    y = d["labels"]
    inside = (top & y).any(1)
    pairs = PairLibrary(paths.data() / "libraries/val/pairs")
    obs = split.observations()
    m = M.build(rt["logbase_1051"], rt["bglogit_1051"], True).eval()
    f2 = score_two_bond(m, split, obs, lib, pairs, needed, np.full(top.shape, -np.inf, np.float32), 8192)
    s = stage2_oof(d, fold_ids, shortlists, f2)
    released = d["forward2_cv"]
    rec.setdefault("rate_table_only", {}).update(
        two_bond_alone_in_shortlist=float(np.where(inside, metrics.hit1(np.where(top, f2, -np.inf), y), 0.).mean()),
        two_bond_trained_alone_in_shortlist=float(np.where(inside, metrics.hit1(np.where(top, released, -np.inf), y), 0.).mean()),
        cascade_with_rate_table_only_two_bond=float(np.where(inside, metrics.hit1(s, y), 0.).mean()))
    OUT.write_text(json.dumps(rec, indent=1))

    checkpoint = paths.data() / "retrain/forward_two_bond_seed1051.pt"
    if checkpoint.exists():
        m = M.load(checkpoint, rt, 1051, True)
        f2 = score_two_bond(m, split, obs, lib, pairs, needed, np.full(top.shape, -np.inf, np.float32), 8192)
        s = stage2_oof(d, fold_ids, shortlists, f2)
        with np.load(paths.data() / "scores/val_oof.npz") as oof:
            h = np.where(inside, metrics.hit1(oof["final"], y), 0.)
        hr = np.where(inside, metrics.hit1(s, y), 0.)
        c = metrics.contrast(hr, h, d["keys"])
        path = paths.RESULTS / "retrain_check.json"
        report = json.loads(path.read_text())
        report["alone_within_shortlist_top1"] = dict(
            released=rec["rate_table_only"]["two_bond_trained_alone_in_shortlist"],
            retrained=float(np.where(inside, metrics.hit1(np.where(top, f2, -np.inf), y), 0.).mean()))
        report["cascade_out_of_fold_top1"] = dict(
            released=float(h.mean()), retrained=float(hr.mean()), difference=c["diff"], ci=c["ci"],
            difference_molecule_averaged=c["diff_macro"], ci_molecule_averaged=c["ci_macro"])
        path.write_text(json.dumps(report, indent=1) + "\n")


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
    if "--two-bond-variants" in sys.argv:
        return check_two_bond_variants(d, split, vlib, rt, rec)

    if "mist_alone" not in rec:
        rec["mist_alone"] = {k: float(metrics.hit1(np.where(valid, d[k], -np.inf), y).mean())
                             for k in ("mist_cosine", "mist_balanced", "mist_whiten")}

    if "single_bond_alone" not in rec.get("rate_table_only", {}):
        m1 = M.build(rt["logbase_1051"], rt["bglogit_1051"], False).eval()   # u = 0 at initialisation
        f1 = score_val(m1, split, vlib, obs)
        ref1 = d["forward1_seed1051"]
        rec.setdefault("rate_table_only", {}).update(
            single_bond_alone=float(metrics.hit1(np.where(valid, f1, -np.inf), y).mean()),
            single_bond_trained_alone_seed1051=float(metrics.hit1(np.where(valid, ref1, -np.inf), y).mean()),
            stage1_with_rate_table_only=float(stage1_oof(d, f1, valid).mean()),
            stage1_with_trained_seed1051=float(stage1_oof(d, ref1, valid).mean()))
        check_two_bond_variants(d, split, vlib, rt, rec)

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
