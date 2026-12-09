"""Learned forward-model parameters and the s = 0 fallback (referee report of 9 December 2026, M4). CPU only.

  python scripts/forward_parameters.py      -> results/forward_parameters.json

1. Background share beta_c = sigmoid(bglogit_c) and protonated-branch weight rho_c = sigmoid(pilogit_c) for each of
   the 20 acquisition conditions, for the three single-cut seeds and the two-cut model. rho_c only acts for
   [M+Na]+ conditions. Each condition's validation spectrum count is given.
2. The fallback s = 0 for candidates without an admissible single-cut hypothesis: how often such candidates occur, how
   many stage-1 shortlist slots they take, and the out-of-fold stage-1 Hit@1 and shortlist recall when they receive
   the background-only score log beta_c instead (validation only; the fusion is refitted out of fold).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.validation import stage1_plan  # noqa: E402

SEEDS = (1051, 1052, 1053)
ION = ("[M+H]+", "[M+Na]+")
ENERGY = ("unrecorded", "<16", "16-31", "31-51", ">=51")


def condition_name(c):
    return f"{ION[c // 10]} / {'Orbitrap' if (c % 10) // 5 else 'other'} / CE {ENERGY[c % 5]}"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main():
    import torch
    torch.set_num_threads(4)
    split = Split("val")
    counts = np.bincount(split.conditions, minlength=20)
    params = {}
    for name, path in [(f"single_cut_seed{s}", paths.MODELS / f"forward_single_bond_seed{s}.pt") for s in SEEDS] + \
            [("two_cut_seed1051", paths.MODELS / "forward_two_bond_seed1051.pt")]:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        params[name] = dict(beta=sigmoid(sd["bglogit"].numpy()).tolist(), rho=sigmoid(sd["pilogit"].numpy()).tolist())
    rows = []
    for c in range(20):
        rows.append(dict(condition=condition_name(c), validation_spectra=int(counts[c]),
                         **{f"beta_{k}": round(v["beta"][c], 4) for k, v in params.items()},
                         **({f"rho_{k}": round(v["rho"][c], 4) for k, v in params.items()} if c >= 10 else {})))
    out = {"conditions": rows}
    beta1 = np.array([params[f"single_cut_seed{s}"]["beta"] for s in SEEDS])
    out["summary"] = dict(
        beta_single_cut_mean_range=[float(beta1.mean(0).min()), float(beta1.mean(0).max())],
        beta_two_cut_range=[float(min(params["two_cut_seed1051"]["beta"])), float(max(params["two_cut_seed1051"]["beta"]))],
        rho_sodium_single_cut_mean_range=[float(np.array([params[f"single_cut_seed{s}"]["rho"] for s in SEEDS]).mean(0)[10:].min()),
                                          float(np.array([params[f"single_cut_seed{s}"]["rho"] for s in SEEDS]).mean(0)[10:].max())],
        rho_sodium_two_cut_range=[float(min(params["two_cut_seed1051"]["rho"][10:])),
                                  float(max(params["two_cut_seed1051"]["rho"][10:]))])
    # s = 0 fallback on validation.
    with np.load(paths.data() / "scores/val.npz") as v:
        d = {k: v[k] for k in ("labels", "keys", "sodium", "mist_balanced", "mist_whiten", "forward1")}
    with np.load(paths.data() / "scores/val_oof.npz") as o:
        oof_top, oof_s1 = o["shortlist"], o["stage1"]
    valid = np.isfinite(d["forward1"])
    zero = valid & (d["forward1"] == 0)
    y = d["labels"]
    log_beta = np.log(beta1).mean(0)[split.conditions]  # mean over the three seeds of log beta_c
    out["fallback"] = dict(
        candidate_share=float(zero.sum() / valid.sum()),
        target_share=float(zero[y].mean()),
        shortlist_slot_share=float((zero & oof_top).sum() / oof_top.sum()),
        lists_with_any=float(zero.any(1).mean()),
        stage1_winner_is_fallback=float(zero[np.arange(len(y)), np.nanargmax(np.where(valid, oof_s1, -np.inf), 1)].mean()))
    d2 = dict(d)
    d2["forward1"] = np.where(zero, log_beta[:, None], d["forward1"]).astype(np.float32)
    res = {}
    for label, dd in (("as_released (s = 0)", d), ("background-only (s = log beta_c)", d2)):
        fold_ids, scores = stage1_plan(dd)
        s1 = scores[fold_ids, np.arange(len(y))]
        top = fusion.shortlist(s1.astype(np.float64))
        h = metrics.hit1(s1.astype(np.float64), y)
        res[label] = dict(stage1=metrics.summary(h, d["keys"], d["sodium"]), shortlist_recall=float((top & y).any(1).mean()),
                          shortlist_recall_for_fallback_targets=float((top & y & zero).any(1)[zero[y]].mean()),
                          fallback_shortlist_slot_share=float((zero & top).sum() / top.sum()), hits=h, top=top)
    a, b = res["as_released (s = 0)"], res["background-only (s = log beta_c)"]
    out["fallback"]["stage1_out_of_fold"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("hits", "top")}
                                             for k, v in res.items()}
    out["fallback"]["background_minus_released_stage1"] = metrics.contrast(b["hits"], a["hits"], d["keys"])
    out["fallback"]["background_minus_released_recall"] = metrics.contrast(
        (b["top"] & y).any(1).astype(float), (a["top"] & y).any(1).astype(float), d["keys"])
    (paths.RESULTS / "forward_parameters.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "conditions"}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
