"""How much do TwinCut's list-dependent scores depend on which decoys are in the list? (referee report M5)

  python scripts/list_sensitivity.py [--queries 1000]    -> results/list_sensitivity.json

Validation only. For a seeded sample of queries with a full 256-candidate list whose TwinCut shortlist keeps the
target:
- Stage 1: nested random sub-lists of 64, 16 and 5 candidates that always keep the target. The MIST balanced and
  whitened similarities are recomputed on each sub-list (they depend on the list through q_b, the distinct-fingerprint
  mean and the Gram matrix), standardised within it with the frozen floors and scored with the frozen stage-1
  weights. The ordering of the sub-list's members is compared with their ordering under the full-list scores.
- Stage 2: nested random sub-lists of the full-list shortlist (32, 16, 8 and 5 finalists, target kept). For a list of
  at most 32 candidates every candidate reaches stage 2, so the sub-list is re-scored by stage 2 alone, with the
  stored two-cut scores (they depend only on the candidate and the spectrum) and recomputed MIST similarities.
Reported per size: share of queries whose top-ranked member is unchanged, the reference's Hit@1 under both scorings,
share of queries whose reference rank changes, and Kendall's tau over each sub-list's members.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.mist import cosine_and_balanced, whiten  # noqa: E402

MODEL = json.loads((paths.MODELS / "fusion.json").read_text())


def stage_scores(stage, bal, wh, fwd, sodium):
    m = np.ones((1, len(bal)), bool)
    X, _ = fusion.features(bal[None], wh[None], fwd[None], m, MODEL[stage]["floors"])
    return fusion.score(X.astype(np.float64), m, np.array([sodium]), MODEL[stage]["weights"])[0]


def mist(prob, packed):
    bits = np.unpackbits(packed, axis=-1).astype(np.float32)
    _, bal = cosine_and_balanced(prob[None], bits)
    return bal[0].astype(np.float32), whiten(packed, prob[None])[0].astype(np.float32)


def compare(full, sub, target_pos):
    """full, sub: scores of the same members. Returns per-query statistics."""
    tau = kendalltau(full, sub).statistic if len(full) > 2 else np.nan
    rank_full = int((full > full[target_pos]).sum()) + 1
    rank_sub = int((sub > sub[target_pos]).sum()) + 1
    return dict(same_top=float(np.argmax(full) == np.argmax(sub)), tau=float(tau),
                hit_full=float(metrics.hit1(full[None], (np.arange(len(full)) == target_pos)[None])[0]),
                hit_sub=float(metrics.hit1(sub[None], (np.arange(len(sub)) == target_pos)[None])[0]),
                rank_changed=float(rank_full != rank_sub))


def summarise(rows, keys):
    out = {}
    for size, recs in rows.items():
        r = {k: np.array([x[k] for x in recs]) for k in recs[0]}
        k = keys[size]
        out[str(size)] = dict(queries=len(recs), same_top_share=float(r["same_top"].mean()),
                              hit1_full_list_scores=float(r["hit_full"].mean()),
                              hit1_recomputed=float(r["hit_sub"].mean()),
                              recomputed_minus_full=metrics.contrast(r["hit_sub"], r["hit_full"], k),
                              reference_rank_changed_share=float(r["rank_changed"].mean()),
                              kendall_tau_median=float(np.nanmedian(r["tau"])), kendall_tau_mean=float(np.nanmean(r["tau"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=1000)
    a = ap.parse_args()
    split = Split("val")
    with np.load(paths.data() / "scores/val.npz") as v:
        d = {k: v[k] for k in ("labels", "keys", "sodium", "mist_balanced", "mist_whiten", "forward1", "forward2")}
    prob = np.load(paths.data() / "mist/val_posterior.npy", mmap_mode="r")
    y, valid = d["labels"], np.isfinite(d["forward1"])
    top = np.isfinite(d["forward2"])
    rng = np.random.default_rng(2615)
    eligible = np.flatnonzero((valid.sum(1) == 256) & (top & y).any(1))
    rows = np.sort(rng.choice(eligible, size=min(a.queries, len(eligible)), replace=False))
    st1, st2 = {64: [], 16: [], 5: []}, {32: [], 16: [], 8: [], 5: []}
    k1, k2 = {s: [] for s in st1}, {s: [] for s in st2}
    for r in rows:
        cols = np.flatnonzero(valid[r])
        t = int(np.flatnonzero(y[r])[0])
        packed = np.asarray(split.fingerprints[split.pool[r, cols]])
        p = np.asarray(prob[r], np.float64)
        sodium = bool(d["sodium"][r])
        bal, wh = mist(p, packed)
        assert np.allclose(bal, d["mist_balanced"][r, cols], rtol=1e-3, atol=1e-2), "recomputed balanced similarity differs"
        assert np.allclose(wh, d["mist_whiten"][r, cols], rtol=1e-3, atol=1e-3), "recomputed whitened similarity differs"
        full1 = stage_scores("stage1", bal, wh, d["forward1"][r, cols], sodium)
        # nested stage-1 sub-lists (positions within cols)
        others = rng.permutation(np.flatnonzero(cols != t))
        tpos = int(np.flatnonzero(cols == t)[0])
        for size in (64, 16, 5):
            members = np.r_[tpos, others[:size - 1]]
            b, w = mist(p, packed[members])
            sub = stage_scores("stage1", b, w, d["forward1"][r, cols[members]], sodium)
            st1[size].append(compare(full1[members], sub, 0))
            k1[size].append(d["keys"][r])
        # stage 2 on the stored shortlist
        sc = np.flatnonzero(top[r])
        spos = np.searchsorted(cols, sc)
        b, w = mist(p, packed[spos])
        full2 = stage_scores("stage2", b, w, d["forward2"][r, sc], sodium)
        tpos2 = int(np.flatnonzero(sc == t)[0])
        others2 = rng.permutation(np.flatnonzero(sc != t))
        for size in (32, 16, 8, 5):
            members = np.r_[tpos2, others2[:size - 1]]
            b, w = mist(p, packed[spos[members]])
            sub = stage_scores("stage2", b, w, d["forward2"][r, sc[members]], sodium)
            st2[size].append(compare(full2[members], sub, 0))
            k2[size].append(d["keys"][r])
    out = dict(queries=int(len(rows)),
               sample="seeded validation queries with 256 candidates whose stored TwinCut shortlist keeps the target",
               stage1=summarise(st1, {s: np.array(v) for s, v in k1.items()}),
               stage2=summarise(st2, {s: np.array(v) for s, v in k2.items()}))
    (paths.RESULTS / "list_sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
