"""Molecule-bootstrap intervals for the data-scaling curves (validation only, no retraining of the networks).

Rescores the four saved single-cut networks (models/scaling/*_owntable.pt) and refits the rate table in each training
fraction, keeps per-spectrum outcomes, and checks every mean against results/review_checks.json (the plotted series).
The intervals describe sampling of validation molecules. Each point is one training run, so they exclude training noise.
Writes reference/scaling_outcomes.npz and results/scaling_intervals.json. Finished series are reused on a rerun.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import metrics, model as M, paths, ratetable  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary  # noqa: E402
from twoexpert.panels import training_panels  # noqa: E402
from review_checks import stage1_oof  # noqa: E402
from scaling import FRACTIONS, SUBSET_SEED, score_val  # noqa: E402

FR = FRACTIONS + (1.0,)
HITS = paths.REFERENCE / "scaling_outcomes.npz"
PLOTTED = {"forward": "forward_alone", "forward_stage1": "stage1_oof",
           "table": "rate_table_only_alone", "table_stage1": "rate_table_only_stage1"}


def main():
    import torch
    torch.set_num_threads(4)
    hits = dict(np.load(HITS)) if HITS.exists() else {}
    split = Split("val")
    obs, valid = split.observations(), split.valid
    with np.load(paths.data() / "scores/val.npz") as z:
        d = {k: z[k] for k in ("labels", "keys", "sodium", "mist_balanced", "mist_whiten")}
    y, keys = d["labels"], d["keys"]
    vlib = BondLibrary(paths.data() / "libraries/val/bonds")
    plotted = json.loads((paths.RESULTS / "review_checks.json").read_text())["scaling_refit_rate_table"]

    def record(series, frac, model):
        f = score_val(model, split, vlib, obs)
        hits[f"{series}_{frac:g}"] = metrics.hit1(np.where(valid, f, -np.inf), y)
        hits[f"{series}_stage1_{frac:g}"] = stage1_oof(d, f, valid)
        np.savez_compressed(HITS, **hits)
        for s in (series, series + "_stage1"):
            print(s, frac, "rerun", hits[f"{s}_{frac:g}"].mean(), "plotted", plotted[f"{frac:g}"][PLOTTED[s]], flush=True)

    rt = np.load(paths.MODELS / "rate_table.npz")
    for frac in FR:
        if f"forward_stage1_{frac:g}" not in hits:
            record("forward", frac, M.load(paths.MODELS / "scaling" / f"single_bond_seed1051_frac{frac}_owntable.pt", rt, 1051, False).eval())
    if any(f"table_stage1_{frac:g}" not in hits for frac in FR):
        tsplit = Split("train")
        tlib = BondLibrary(paths.data() / "libraries/train/bonds")
        panels, merged = training_panels(tsplit, tlib), ratetable.merged_library(tlib)
        for frac in FR:
            if f"table_stage1_{frac:g}" in hits:
                continue
            n = len(panels)
            keep = np.sort(np.random.default_rng(SUBSET_SEED).permutation(n)[:int(round(frac * n))])
            t = ratetable.fit([panels[i] for i in keep], merged, tsplit.conditions, tsplit.observations(), seeds=(1051,))[1051]
            record("table", frac, M.build(t["logbase"], t["bglogit"], False).eval())

    out = {"note": "percentile molecule-bootstrap 95% intervals, per spectrum; one training run per point", "points": {}, "contrasts": {}}
    for s, name in PLOTTED.items():
        for frac in FR:
            h = hits[f"{s}_{frac:g}"]
            c = metrics.contrast(h, np.zeros_like(h), keys)
            out["points"][f"{s}_{frac:g}"] = dict(top1=float(h.mean()), ci=c["ci"], plotted=plotted[f"{frac:g}"][name])
        for a, b in ((.25, .125), (.5, .125), (1.0, .125), (1.0, .5)):
            out["contrasts"][f"{s}: {a:g} - {b:g}"] = metrics.contrast(hits[f"{s}_{a:g}"], hits[f"{s}_{b:g}"], keys)
    for s in ("", "_stage1"):
        out["contrasts"][f"forward{s} - table{s} at 1"] = metrics.contrast(hits[f"forward{s}_1"], hits[f"table{s}_1"], keys)
    (paths.RESULTS / "scaling_intervals.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
