"""Review check: robustness of TwinCut to the two-bond model's training seed.

  python scripts/score_seed_variants.py            # GPU recommended; writes data/scores/seeds/<split>_variants.npz
  python scripts/seed_robustness.py                # -> results/seed_robustness.json

For each two-bond checkpoint: (1) the outer-fold validation cascade (as in fit_fusion.py), its gain over a single-bond
stage 2 and its difference from the 40-weight ensemble; (2) a frozen-model refit of stage 2 on validation with the
released protocol (control shortlist), applied to MassBank and GNPS (the first external sets; the fresh confirmatory
set is deliberately not used). Stage 1 and MIST are unchanged, so every variant shares the same shortlists. The
published numbers come from the released score bundles (--reference-bundles); variants are scored on
data/scores/<set>_shortlist.npy, which may differ from the released shortlist at boundary cells when the external
pipeline was rebuilt on another platform (reported under published_reference).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from twoexpert.validation import stage2_oof  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=Path, default=paths.data() / "scores/seeds")
    ap.add_argument("--reference-bundles", type=Path, default=paths.data() / "scores",
                    help="folder with the released massbank.npz and gnps.npz")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "seed_robustness.json")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    D = paths.data()
    outcomes = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    frozen = json.loads((paths.MODELS / "fusion.json").read_text())
    config = json.loads((paths.ROOT / "configs/pipeline.json").read_text())

    v = dict(np.load(D / "scores/val.npz"))
    y, keys, sodium = v["labels"], v["keys"], v["sodium"]
    with np.load(D / "scores/val_fold_plan.npz") as plan:
        fold_ids, fold_scores = plan["fold_ids"], plan["scores"]
    shortlists = np.array([fusion.shortlist(s.astype(np.float64)) for s in fold_scores])
    rows = np.arange(len(y))
    inside = (shortlists[fold_ids, rows] & y).any(1)
    control = np.isfinite(v["forward2"])
    inside_c = (control & y).any(1)
    h_single = np.where(inside, metrics.hit1(stage2_oof(v, fold_ids, shortlists, v["forward1_seed1051"]), y), 0.)
    ensemble_val = outcomes["val_stack40"].astype(np.float64)

    variants = {"val": dict(np.load(a.variants / "val_variants.npz"))}
    if "1051" in variants["val"]:
        variants["val"]["1051gpu"] = variants["val"].pop("1051")
    variants["val"]["1051"] = v["forward2_cv"]          # the released CPU scores reproduce the paper exactly

    external = {}
    for name in ("massbank", "gnps"):
        path = a.variants / f"{name}_variants.npz"
        if not path.exists():
            continue
        d = dict(np.load(a.reference_bundles / f"{name}.npz"))
        with (paths.REFERENCE / f"{name}_queries.tsv").open(encoding="utf8") as f:
            flag = {r["identifier"]: r["in_mist_augmentation_set"] == "1" for r in csv.DictReader(f, delimiter="\t")}
        overlap = np.array([flag[str(i)] for i in d["identifiers"]])
        d["primary"] = ~overlap if config["external_sets"][name]["exclude_mist_augmentation_molecules"] \
            else np.ones(len(overlap), bool)
        valid = np.isfinite(d["mist_balanced"])
        _, top_pub, _, final_pub = fusion.apply_frozen(frozen, d["mist_balanced"], d["mist_whiten"], d["forward1"],
                                                       d["sodium"], valid, lambda t: d["forward2"])
        h_pub = metrics.hit1(final_pub, d["labels"])
        var = dict(np.load(path))
        rebuilt_path = D / "scores" / f"{name}_shortlist.npy"
        d["top"] = np.load(rebuilt_path) if rebuilt_path.exists() else top_pub
        assert all(np.array_equal(np.isfinite(x), d["top"]) for x in var.values()), "variants not on the shortlist"
        if "1051" in var:
            var["1051gpu"] = var["1051"]
        d["variants"] = var
        d["published_reference"] = dict(
            top1=float(h_pub[d["primary"]].mean()),
            shortlist_cells_differing_from_rebuilt=int((top_pub != d["top"]).sum()),
            lists_with_differing_shortlist=int((top_pub != d["top"]).any(1).sum()),
            targets_affected=int(((top_pub != d["top"]) & d["labels"]).any(1).sum()))
        d["ensemble"] = outcomes[f"{name}_stack40"].astype(np.float64)
        external[name] = d

    res = {}
    for tag, f2 in variants["val"].items():
        h = np.where(inside, metrics.hit1(stage2_oof(v, fold_ids, shortlists, f2), y), 0.)
        r = dict(val_cascade=float(h.mean()), val_cascade_macro=metrics.macro(h, keys),
                 val_two_bond_gain=metrics.contrast(h, h_single, keys),
                 val_minus_ensemble=metrics.contrast(h, ensemble_val, keys))
        X2, floors2 = fusion.features(v["mist_balanced"], v["mist_whiten"], np.where(control, f2, -np.inf), control)
        W2 = fusion.fit(X2.astype(np.float32)[inside_c], control[inside_c], y[inside_c], sodium[inside_c],
                        keys[inside_c])
        r["stage2_refit"] = dict(weights=np.round(W2, 4).tolist(),
                                 max_abs_diff_to_frozen=float(np.abs(W2 - np.array(frozen["stage2"]["weights"])).max()))
        hits, ks = [], []
        for name, d in external.items():
            if tag not in d["variants"]:
                continue
            f2e = d["variants"][tag]
            Xe, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], f2e, d["top"], floors2)
            he = metrics.hit1(fusion.score(Xe.astype(np.float64), d["top"], d["sodium"], W2), d["labels"])
            p, k = d["primary"], d["keys"][d["primary"]]
            r[name] = dict(top1=float(he[p].mean()), top1_macro=metrics.macro(he[p], k),
                           minus_ensemble=metrics.contrast(he[p], d["ensemble"][p], k))
            if tag == "1051":
                r[name]["published_reference"] = d["published_reference"]
            hits.append(he[p] - d["ensemble"][p])
            ks.append(k)
        if len(hits) == 2:
            r["pooled_minus_ensemble"] = metrics.contrast(np.concatenate(hits), np.zeros(sum(map(len, hits))),
                                                          np.concatenate(ks))
        res[tag] = r
        print(tag, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()
                               if isinstance(x, float)}), flush=True)

    seeds = [t for t in ("1051", "1052", "1053", "1054", "1055") if t in res]

    def spread(get):
        x = np.array([get(res[t]) for t in seeds])
        return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None, min=float(x.min()),
                    max=float(x.max()), values={t: float(get(res[t])) for t in seeds})

    summary = dict(seeds=seeds, val_cascade=spread(lambda r: r["val_cascade"]),
                   val_two_bond_gain=spread(lambda r: r["val_two_bond_gain"]["diff"]),
                   val_minus_ensemble_macro=spread(lambda r: r["val_minus_ensemble"]["diff_macro"]))
    for name in external:
        if all(name in res[t] for t in seeds):
            summary[f"{name}_top1"] = spread(lambda r: r[name]["top1"])
            summary[f"{name}_minus_ensemble_macro"] = spread(lambda r: r[name]["minus_ensemble"]["diff_macro"])
            summary[f"{name}_minus_ensemble_macro_ci_low"] = spread(lambda r: r[name]["minus_ensemble"]["ci_macro"][0])
    if all("pooled_minus_ensemble" in res[t] for t in seeds):
        summary["pooled_minus_ensemble_macro"] = spread(lambda r: r["pooled_minus_ensemble"]["diff_macro"])
        summary["pooled_minus_ensemble_macro_ci_low"] = spread(lambda r: r["pooled_minus_ensemble"]["ci_macro"][0])
    a.out.write_text(json.dumps(dict(note=__doc__.strip().splitlines()[0], variants=res, summary=summary), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
