"""Regenerate every table of the paper from the score bundles in data/scores and the frozen models.

  python scripts/evaluate.py            -> results/tables.json, results/tables.md

Validation numbers are out of fold (3 molecule-grouped folds); external numbers use the frozen all-validation model.
All Hit@1 values credit ties fractionally; intervals are 95% molecule-cluster bootstrap intervals (2,500 resamples).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402

EXTERNAL = ("massbank", "gnps", "gnps_fresh")
NAMES = {"massbank": "MassBank", "gnps": "GNPS", "gnps_fresh": "GNPS, fresh set"}
POOLED = ("massbank", "gnps")  # the pooled analysis defined after the first external look


def bundle(name):
    d = np.load(paths.data() / f"scores/{name}.npz")
    d = {k: d[k] for k in d.files}
    if name != "val" and "primary" not in d:
        # MIST-augmentation overlap flags from reference/<name>_queries.tsv; the primary set follows configs/pipeline.json
        import csv
        with (paths.REFERENCE / f"{name}_queries.tsv").open(encoding="utf8") as f:
            flag = {r["identifier"]: r["in_mist_augmentation_set"] == "1" for r in csv.DictReader(f, delimiter="\t")}
        d["mist4m_overlap"] = np.array([flag[str(i)] for i in d["identifiers"]])
        cfg = json.loads((paths.ROOT / "configs/pipeline.json").read_text())["external_sets"][name]
        d["primary"] = ~d["mist4m_overlap"] if cfg["exclude_mist_augmentation_molecules"] else np.ones(len(d["labels"]), bool)
    return d


def system_row(h, d, top5=None):
    r = metrics.summary(h, d["keys"], d["sodium"])
    if top5 is not None:
        r["top5"] = float(top5.mean())
    return r


def head_oof(d, top, forward, inside, shared=False, channels=(0, 1, 2)):
    """Out-of-fold stage-2 head on a fixed shortlist; misses outside the shortlist count as 0."""
    X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], forward, top)
    X = X[..., list(channels)].astype(np.float32)
    ion = np.zeros_like(d["sodium"]) if shared else d["sodium"]
    s = np.full(top.shape, -np.inf)
    s[inside] = fusion.out_of_fold(X[inside], top[inside], d["labels"][inside], ion[inside], d["keys"][inside])
    return np.where(inside, metrics.hit1(s, d["labels"]), 0.), s


def validation(model, ref):
    d = bundle("val")
    oof = np.load(paths.data() / "scores/val_oof.npz")
    y, keys = d["labels"], d["keys"]
    valid = np.isfinite(d["mist_balanced"])
    top = np.isfinite(d["forward2"])
    inside = (top & y).any(1)
    final = oof["final"].astype(np.float64)
    rows = {}
    rows["MIST cosine (published scoring)"] = metrics.hit1(np.where(valid, d["mist_cosine"], -np.inf), y)
    rows["Forward model alone (single-bond)"] = metrics.hit1(np.where(valid, d["forward1"], -np.inf), y)
    rows["Stage 1 (6 weights)"] = metrics.hit1(oof["stage1"].astype(np.float64), y)
    rows["Two-expert cascade (12 weights)"] = np.where(inside, metrics.hit1(final, y), 0.)
    rows["20-channel stack (40 weights)"] = ref["val_stack40"].astype(np.float64)
    h_single, _ = head_oof(d, top, np.where(top, d["forward1_seed1051"], -np.inf), inside)
    h_8, _ = head_oof(d, top, d["forward2"], inside, shared=True, channels=(2, 1))
    t5 = {"Two-expert cascade (12 weights)": np.where(inside, metrics.hitk(np.where(np.isfinite(final), final, -1e30), y, 5), 0.),
          "Stage 1 (6 weights)": metrics.hitk(np.where(valid, oof["stage1"], -1e30), y, 5)}
    out = dict(spectra=int(len(y)), molecules=int(len(np.unique(keys))), shortlist_recall=float(inside.mean()),
               systems={k: system_row(v, d, t5.get(k)) for k, v in rows.items()})
    main = rows["Two-expert cascade (12 weights)"]
    out["contrasts"] = {
        "cascade - stack": metrics.contrast(main, rows["20-channel stack (40 weights)"], keys),
        "cascade - stage 1": metrics.contrast(main, rows["Stage 1 (6 weights)"], keys),
        "cascade - single-bond stage 2": metrics.contrast(main, h_single, keys),
        "8-weight variant - cascade": metrics.contrast(h_8, main, keys),
        "cascade - MIST cosine": metrics.contrast(main, rows["MIST cosine (published scoring)"], keys)}
    out["ablations"] = {"single-bond stage 2 (12 weights)": system_row(h_single, d),
                        "8-weight variant (shared 2-weight stage 2)": system_row(h_8, d)}
    return out


def external(name, model, model8, ref):
    d = bundle(name)
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    valid = np.isfinite(d["mist_balanced"])

    def stored_forward2(top):
        assert np.array_equal(np.isfinite(d["forward2"]), top), "stored two-bond scores do not cover this shortlist"
        return d["forward2"]
    s1, top, f2, final = fusion.apply_frozen(model, d["mist_balanced"], d["mist_whiten"], d["forward1"], sodium, valid,
                                             stored_forward2)
    parity = float(np.abs(np.where(top, final, 0.) - np.where(top, d["final_reference"], 0.)).max())
    # 8-weight variant: same shortlist, stage 2 = two-bond score + whiten standardised within the 32, shared weights
    w, _ = fusion.standardise(d["mist_whiten"], top, model8["stage2"]["floor"])
    s8 = np.where(top, model8["stage2"]["weights"][0] * np.where(top, f2, 0.) + model8["stage2"]["weights"][1] * w, -np.inf)
    rows = {"MIST cosine (published scoring)": metrics.hit1(np.where(valid, d["mist_cosine"], -np.inf), y),
            "MIST seven-transform head (14 weights)": ref[f"{name}_mist7"].astype(np.float64),
            "Stage 1 (6 weights)": metrics.hit1(s1, y),
            "Two-expert cascade (12 weights)": metrics.hit1(final, y),
            "20-channel stack (40 weights)": ref[f"{name}_stack40"].astype(np.float64),
            "8-weight variant": metrics.hit1(s8, y)}
    t5 = {"Two-expert cascade (12 weights)": metrics.hitk(np.where(np.isfinite(final), final, -1e30), y, 5)}
    # Every query is scored; results are reported on the pre-registered primary set (GNPS: molecules in MIST's
    # 4M augmentation set removed before scoring). Subsetting happens only here, after scoring.
    p = d["primary"]
    parity_hits = bool(np.array_equal(metrics.hit1(final, y), metrics.hit1(d["final_reference"].astype(np.float64), y)))
    rows = {k: v[p] for k, v in rows.items()}
    t5 = {k: v[p] for k, v in t5.items()}
    d = {k: (v[p] if k in ("labels", "keys", "sodium", "mist4m_overlap") else v) for k, v in d.items()}
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    top = top[p]
    out = dict(scored_queries=int(len(p)), hits_identical_to_frozen_scores=parity_hits,spectra=int(len(y)), molecules=int(len(np.unique(keys))), sodiated_spectra=int(sodium.sum()),
               shortlist_recall=float((top & y).any(1).mean()), parity_with_frozen_scores=parity,
               systems={k: system_row(v, d, t5.get(k)) for k, v in rows.items()})
    main = rows["Two-expert cascade (12 weights)"]
    out["contrasts"] = {k: metrics.contrast(main, rows[b], keys) for k, b in (
        ("cascade - stack", "20-channel stack (40 weights)"), ("cascade - MIST seven-transform head", "MIST seven-transform head (14 weights)"),
        ("cascade - MIST cosine", "MIST cosine (published scoring)"))}
    out["contrasts"]["8-weight variant - cascade"] = metrics.contrast(rows["8-weight variant"], main, keys)
    if d["mist4m_overlap"].any():
        m = ~d["mist4m_overlap"]
        out["excluding_mist_training_overlap"] = dict(
            spectra=int(m.sum()), molecules=int(len(np.unique(keys[m]))),
            systems={k: metrics.summary(v[m], keys[m]) for k, v in rows.items()},
            cascade_minus_stack=metrics.contrast(main[m], rows["20-channel stack (40 weights)"][m], keys[m]))
    return out, {k: v for k, v in rows.items()}, keys


def pooled(per_set):
    """Both external sets together. No molecule occurs in both, so the InChIKey block identifies the cluster."""
    keys = np.concatenate([k for _, k in per_set.values()])
    assert sum(len(np.unique(k)) for _, k in per_set.values()) == len(np.unique(keys))
    out = {}
    for a, b in (("Two-expert cascade (12 weights)", "20-channel stack (40 weights)"),
                 ("8-weight variant", "Two-expert cascade (12 weights)"),
                 ("Two-expert cascade (12 weights)", "MIST cosine (published scoring)")):
        ha = np.concatenate([r[a] for r, _ in per_set.values()])
        hb = np.concatenate([r[b] for r, _ in per_set.values()])
        out[f"{a} - {b}"] = dict(spectra=int(len(ha)), molecules=int(len(np.unique(keys))),
                                 a_top1=float(ha.mean()), b_top1=float(hb.mean()),
                                 a_macro=metrics.macro(ha, keys), b_macro=metrics.macro(hb, keys),
                                 **metrics.contrast(ha, hb, keys))
    return out


def pct(x):
    return f"{100 * x:.2f}"


def ci(c):
    return f"{100 * c[0]:+.2f} to {100 * c[1]:+.2f}"


def markdown(t):
    lines = ["# Tables (generated by scripts/evaluate.py)", ""]
    for title, block in (("Validation (MassSpecGym, out of fold)", t["validation"]),
                         *((f"{NAMES[n]} (external)", t["external"][n]) for n in EXTERNAL)):
        lines += [f"## {title}", "", f"{block['spectra']} spectra, {block['molecules']} molecules.", "",
                  "| System | Hit@1 | molecule-averaged | [M+H]+ | [M+Na]+ |", "|---|---:|---:|---:|---:|"]
        for name, r in block["systems"].items():
            na = "" if r.get("sodiated") is None else pct(r["sodiated"])
            lines.append(f"| {name} | {pct(r['top1'])} | {pct(r['top1_macro'])} | {pct(r['protonated'])} | {na} |")
        lines += ["", "| Contrast | per spectrum (95% CI) | molecule-averaged (95% CI) |", "|---|---:|---:|"]
        for name, c in block["contrasts"].items():
            lines.append(f"| {name} | {100 * c['diff']:+.2f} ({ci(c['ci'])}) | {100 * c['diff_macro']:+.2f} ({ci(c['ci_macro'])}) |")
        lines.append("")
    lines += ["## Both external sets pooled", "", "| Contrast | per spectrum (95% CI) | molecule-averaged (95% CI) |",
              "|---|---:|---:|"]
    for name, c in t["pooled"].items():
        lines.append(f"| {name} | {100 * c['diff']:+.2f} ({ci(c['ci'])}) | {100 * c['diff_macro']:+.2f} ({ci(c['ci_macro'])}) |")
    return "\n".join(lines) + "\n"


def main():
    import torch
    torch.set_num_threads(4)
    model = json.loads((paths.MODELS / "fusion.json").read_text())
    model8 = json.loads((paths.MODELS / "fusion_8weight_ablation.json").read_text())
    ref = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    t = dict(validation=validation(model, ref), external={})
    per_set = {}
    for name in EXTERNAL:
        t["external"][name], rows, keys = external(name, model, model8, ref)
        per_set[name] = (rows, keys)
    t["pooled"] = pooled({k: per_set[k] for k in POOLED})
    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / "tables.json").write_text(json.dumps(t, indent=1))
    (paths.RESULTS / "tables.md").write_text(markdown(t))
    print(markdown(t))


if __name__ == "__main__":
    main()
