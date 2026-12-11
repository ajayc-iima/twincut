"""Checks requested in the second review, from validation data and saved scores only. Writes results/review2_checks.json.

1. Test lists with and without the 175 spectra whose targets are in MIST's augmentation set (frozen scores, no refit).
2. Validation reweighted to each external set: joint, mass only, length only, and [M+H]+ only.
3. Shortlist size: stage-1 recall@k and the out-of-fold cascade with 8, 16, 24 or 32 shortlisted candidates.
4. Uninformative spectrum with the matched stage-1 shortlist kept (stage 2 only), validation and test.
5. Donor statistics: share of donors that are same-formula isomers or present in the recipient's candidate list.
6. Second charge carrier inside stage 1: single-bond models retrained with the Na+-retaining branch only.
7. The 12 fitted weights.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import controls, fusion, metrics, mist, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.validation import stage2_oof  # noqa: E402
from evaluate import bundle  # noqa: E402
from stratify import bands  # noqa: E402

MODEL = json.loads((paths.MODELS / "fusion.json").read_text())


def frozen_final(d):
    valid = np.isfinite(d["mist_balanced"])
    return fusion.apply_frozen(MODEL, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"], valid,
                               lambda top: d["forward2"])


def stage2_frozen(b, w, f, top, sodium):
    X, _ = fusion.features(b, w, f, top, MODEL["stage2"]["floors"])
    return fusion.score(X.astype(np.float64), top, sodium, MODEL["stage2"]["weights"])


def blind_mist(split_pool, split_valid, fingerprints):
    """MIST channels without the spectrum: balanced list-only term; whitened with the all-candidate bit mean as p."""
    bal = np.full(split_valid.shape, -np.inf, np.float32)
    whi = bal.copy()
    groups = {}
    for i, row in enumerate(split_pool):
        groups.setdefault(row.tobytes(), []).append(i)
    for ix in groups.values():
        mols = split_pool[ix[0]][split_pool[ix[0]] >= 0]
        packed = np.asarray(fingerprints[mols])
        bits = np.unpackbits(packed, axis=-1).astype(np.float32)
        q = (bits.sum(0) + .5) / (len(bits) + 1)
        bal[ix, :len(mols)] = -(np.log(q / (1 - q)) @ bits.T)
        whi[ix, :len(mols)] = mist.whiten(packed, np.repeat(np.clip(bits.mean(0), 1e-6, 1 - 1e-6)[None], len(ix), 0))
    return bal, whi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-library", type=Path, default=paths.data() / "review_inputs/test",
                        help="directory with the official test candidate pool.npy and packed fp.npy")
    parser.add_argument("--sodium-only-scores", type=Path, default=paths.data() / "review_inputs/sodium_only_val.npy",
                        help="validation scores of the sodium-retaining-only single-bond model")
    a = parser.parse_args()
    import torch
    torch.set_num_threads(6)
    rec = {}
    # 1
    t = bundle("test")
    _, top_t, _, final_t = frozen_final(t)
    h = metrics.hit1(final_t, t["labels"])
    m = ~t["mist4m_overlap"]
    rec["test_overlap"] = dict(all=dict(spectra=int(len(h)), top1=float(h.mean())),
                               without_overlap=dict(spectra=int(m.sum()), molecules=int(len(np.unique(t["keys"][m]))),
                                                    top1=float(h[m].mean()), top1_macro=metrics.macro(h[m], t["keys"][m])),
                               overlap_only=dict(spectra=int((~m).sum()), top1=float(h[~m].mean())))
    # 2
    v = bundle("val")
    with np.load(paths.data() / "scores/val_oof.npz") as oof:
        hv = np.where((oof["shortlist"] & v["labels"]).any(1), metrics.hit1(oof["final"], v["labels"]), 0.)
        s1 = oof["stage1"].astype(np.float64)
    mv, lv = bands(v)
    rw = {}
    for name in ("massbank", "gnps", "gnps_fresh"):
        e = bundle(name)
        p = e["primary"]
        me, le = bands(e)
        me, le, se = me[p], le[p], e["sodium"][p]

        def reweight(cv, ce, mask_v=None, mask_e=None):
            mask_v = np.ones(len(hv), bool) if mask_v is None else mask_v
            mask_e = np.ones(len(ce), bool) if mask_e is None else mask_e
            w = np.zeros(len(hv))
            for c in np.unique(ce[mask_e]):
                src = mask_v & (cv == c)
                if src.any():
                    w[src] = (ce[mask_e] == c).mean() / src.sum()
            return float((w * hv).sum() / w.sum())
        rw[name] = dict(joint=reweight(mv * 10 + lv, me * 10 + le), mass_only=reweight(mv, me), length_only=reweight(lv, le),
                        protonated_joint=reweight(mv * 10 + lv, me * 10 + le, ~v["sodium"], ~se),
                        validation_protonated_unweighted=float(hv[~v["sodium"]].mean()))
    rec["reweighting"] = rw
    # 3
    y = v["labels"]
    rec["stage1_recall_at_k"] = {str(k): float(metrics.hitk(np.where(np.isfinite(s1), s1, -1e30), y, k).mean())
                                 for k in (1, 5, 8, 16, 24, 32, 64, 128, 256)}
    top32 = np.isfinite(v["forward2"])
    with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
        fold_ids, scores = plan["fold_ids"], plan["scores"]
    sweep = {}
    for k in (8, 16, 24, 32):
        shortlists = np.array([fusion.shortlist(s.astype(np.float64), k) for s in scores])
        topk = shortlists[fold_ids, np.arange(len(y))]
        inside = (topk & y).any(1)
        s = stage2_oof(v, fold_ids, shortlists, v["forward2_cv"])
        sweep[str(k)] = dict(recall=float(inside.mean()), cascade_top1=float(np.where(inside, metrics.hit1(s, y), 0.).mean()))
    rec["shortlist_size"] = sweep
    # 4
    split = Split("val")
    bal_b, whi_b = blind_mist(split.pool, split.valid, split.fingerprints)
    inside = (top32 & y).any(1)
    zero = np.where(top32, 0., -np.inf)
    hb = np.where(inside, metrics.hit1(stage2_frozen(bal_b, whi_b, zero, top32, v["sodium"]), y), 0.)
    rec["uninformative_fixed_shortlist"] = dict(validation=float(hb.mean()), validation_chance=float(np.where(inside, 1 / top32.sum(1), 0.).mean()))
    pool_t = np.load(a.test_library / "pool.npy")
    fp_t = np.load(a.test_library / "fp.npy", mmap_mode="r")
    valid_t = pool_t >= 0
    bal_t, whi_t = blind_mist(pool_t, valid_t, fp_t)
    inside_t = (top_t & t["labels"]).any(1)
    ht = np.where(inside_t, metrics.hit1(stage2_frozen(bal_t, whi_t, np.where(top_t, 0., -np.inf), top_t, t["sodium"]), t["labels"]), 0.)
    rec["uninformative_fixed_shortlist"].update(test=float(ht.mean()), test_chance=float(np.where(inside_t, 1 / top_t.sum(1), 0.).mean()))
    # 5
    donor = controls.swap_donors(v["keys"], v["sodium"], np.asarray(split.peaks[:, 0, 0]))
    formula = np.array([r["formula"] for r in split.metadata])
    target = np.load(split.root / "query_molecule_indices.npy")[split.query_ids]
    in_list = np.array([target[donor[i]] in set(split.pool[i][split.pool[i] >= 0].tolist()) for i in range(len(donor))])
    rec["donors_validation"] = dict(same_formula=float((formula[donor] == formula).mean()), donor_target_in_recipient_list=float(in_list.mean()),
                                    same_molecule=int((v["keys"][donor] == v["keys"]).sum()))
    # 6
    pi0 = np.load(a.sodium_only_scores)
    valid = np.isfinite(v["mist_balanced"])

    def stage1_oof(f):
        X, _ = fusion.features(v["mist_balanced"], v["mist_whiten"], f, valid)
        return metrics.hit1(fusion.out_of_fold(X.astype(np.float32), valid, y, v["sodium"], v["keys"]), y)
    h_dual, h_pi0 = stage1_oof(v["forward1"]), stage1_oof(pi0)
    na = v["sodium"]
    rec["second_carrier_stage1"] = dict(dual=float(h_dual.mean()), single_carrier=float(h_pi0.mean()),
                                        sodiated_dual=float(h_dual[na].mean()), sodiated_single=float(h_pi0[na].mean()),
                                        sodiated_diff=metrics.contrast(h_dual[na], h_pi0[na], v["keys"][na]))
    # 7
    rec["weights"] = {s: MODEL[s]["weights"] for s in ("stage1", "stage2")}
    (paths.RESULTS / "review2_checks.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
