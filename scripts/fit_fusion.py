"""Fit the two-stage fusion on MassSpecGym validation (molecule-grouped 3-fold cross-validation), then refit on all
of validation.

Reads data/scores/val.npz and val_fold_plan.npz after score_mist.py, score_forward.py, shortlist.py and
score_forward.py --two-bond. The fold-specific forward scores are reused by the validation ablations.
Writes data/scores/val_oof.npz and results/validation_fit.json (out-of-fold accuracy, the all-validation refit and
its distance to the frozen models/fusion.json). --write-model replaces models/fusion.json with the refit.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from twoexpert.validation import stage2_oof  # noqa: E402

THREADS = 4  # L-BFGS refits drift at the 1e-3 level with the thread count; the frozen weights used 4


def load():
    d = np.load(paths.data() / "scores/val.npz")
    return {k: d[k] for k in d.files}


def stage1_oof(d):
    valid = np.isfinite(d["mist_balanced"])
    X, floors = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid)
    s = fusion.out_of_fold(X.astype(np.float32), valid, d["labels"], d["sodium"], d["keys"])
    return s.astype(np.float32), X, floors, valid


def main():
    import torch
    torch.set_num_threads(THREADS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-model", action="store_true")
    a = ap.parse_args()
    d = load()
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    old_s1, X1, floors1, valid = stage1_oof(d)
    top = fusion.shortlist(old_s1.astype(np.float64))
    f2 = d["forward2"]
    # The shortlist is the set of cells the two-bond model was scored on. L-BFGS is not bitwise reproducible across
    # runs (score drift ~1e-5), so a fresh stage-1 fit can move a few rank-32 boundary cells; they are counted here.
    drift = int((top != np.isfinite(f2)).sum())
    top = np.isfinite(f2)
    inside = (top & y).any(1)
    X2, floors2 = fusion.features(d["mist_balanced"], d["mist_whiten"], f2, top)
    X2 = X2.astype(np.float32)
    W1 = fusion.fit(X1.astype(np.float32), valid, y, sodium, keys)
    W2 = fusion.fit(X2[inside], top[inside], y[inside], sodium[inside], keys[inside])
    with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
        fold_ids, scores = plan["fold_ids"], plan["scores"]
    rows = np.arange(len(y))
    s1 = scores[fold_ids, rows]
    shortlists = np.array([fusion.shortlist(s.astype(np.float64)) for s in scores])
    top = shortlists[fold_ids, rows]
    inside = (top & y).any(1)
    forward = d["forward2_cv"]
    if np.any(shortlists.any(0) & ~np.isfinite(forward)):
        raise ValueError("Missing fold-specific two-bond scores. Rerun score_forward.py val --two-bond.")
    s2 = stage2_oof(d, fold_ids, shortlists, forward)
    single = stage2_oof(d, fold_ids, shortlists, d["forward1_seed1051"])
    shared = stage2_oof(d, fold_ids, shortlists, forward, channels=(2, 1), shared=True)
    h_final = np.where(inside, metrics.hit1(s2, y), 0.)
    h_stage1 = metrics.hit1(s1, y)
    frozen = json.loads((paths.MODELS / "fusion.json").read_text())
    rec = dict(
        spectra=int(len(y)), molecules=int(len(np.unique(keys))), shortlist_recall=float(inside.mean()),
        shortlist_cells_moved_by_refit_drift=drift,
        stage1_oof=metrics.summary(h_stage1, keys, sodium), final_oof=metrics.summary(h_final, keys, sodium),
        final_oof_top5=float(np.where(inside, metrics.hitk(np.where(np.isfinite(s2), s2, -1e30), y, 5), 0.).mean()),
        refit=dict(stage1=dict(weights=W1.tolist(), floors=floors1), stage2=dict(weights=W2.tolist(), floors=floors2)),
        max_abs_difference_to_frozen=dict(
            stage1_weights=float(np.abs(W1 - np.array(frozen["stage1"]["weights"])).max()),
            stage2_weights=float(np.abs(W2 - np.array(frozen["stage2"]["weights"])).max()),
            stage1_floors=float(np.abs(np.array(floors1) - frozen["stage1"]["floors"]).max()),
            stage2_floors=float(np.abs(np.array(floors2) - frozen["stage2"]["floors"]).max())))
    np.savez_compressed(paths.data() / "scores/val_oof.npz", stage1=s1, final=s2,
                        single=single, shared=shared, shortlist=top)
    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / "validation_fit.json").write_text(json.dumps(rec, indent=1))
    if a.write_model:
        frozen["stage1"].update(weights=W1.tolist(), floors=floors1)
        frozen["stage2"].update(weights=W2.tolist(), floors=floors2)
        (paths.MODELS / "fusion.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "refit"}, indent=1))


if __name__ == "__main__":
    main()
