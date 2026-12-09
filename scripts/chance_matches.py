"""Chance-match control for fragment-mass matches (referee report of 9 December 2026, M4). Validation only; CPU.

  python scripts/chance_matches.py [--queries 1500]   -> results/chance_matches.json

For a seeded sample of [M+H]+ validation queries whose out-of-fold shortlist retains the target:
1. Hypothesis load: distinct single-cut and two-cut hypothesis masses per shortlisted candidate (below precursor
   - 1.5 Da), and the fraction of the m/z range [10, precursor - 1.5] covered by their 2-sigma and 5-sigma windows.
2. Match counts: peaks with at least one admissible hypothesis within 2 sigma and 5 sigma, for the target and the
   other finalists, on the measured peaks and on two decoy peak sets:
     offset  every peak moved by a random +-U(0.3, 0.7) Da (a non-physical mass defect);
     integer every peak moved by a random nonzero integer in +-[3, 15] Da (keeps a plausible mass defect).
3. The two-cut forward score recomputed on each decoy peak set (same model, conditions, weights and sigma), and
   the out-of-fold stage-2 fusion re-run with that score in place of the measured one.
4. The illustrated case (MassSpecGymID0237093): match counts for the reference and the stage-1 winner on the
   measured peaks and averaged over 50 draws of each decoy.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, model as M, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402
from twoexpert.spectra import PROTON  # noqa: E402

CASE = "MassSpecGymID0237093"


def decoy_offsets(kind, shape, rng):
    if kind == "offset":
        return rng.uniform(.3, .7, shape) * rng.choice([-1., 1.], shape)
    if kind == "integer":
        return rng.integers(3, 16, shape) * rng.choice([-1., 1.], shape)
    return np.zeros(shape)


def peak_table(split, row):
    pk = np.asarray(split.peaks[row][1:], float)
    prec = float(split.metadata[row]["precursor_mz"])
    keep = (pk[:, 0] > 0) & (pk[:, 1] > 0) & (pk[:, 0] < prec - 1.5)
    return pk[keep, 0], prec


def hyp_mz(lib_mass, off, idx, prec):
    a, b = off[idx], off[idx + 1]
    mz = np.unique(np.round(np.asarray(lib_mass[a:b], float) + PROTON, 4))
    return mz[mz < prec - 1.5]


def coverage(mz, prec, k):
    lo_range, hi_range = 10., prec - 1.5
    if len(mz) == 0 or hi_range <= lo_range:
        return 0.
    s = k * np.maximum(.0025, mz * 12e-6)
    lo, hi = np.clip(mz - s, lo_range, hi_range), np.clip(mz + s, lo_range, hi_range)
    total, cur_lo, cur_hi = 0., lo[0], hi[0]
    for a, b in zip(lo[1:], hi[1:]):
        if a > cur_hi:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = a, b
        else:
            cur_hi = max(cur_hi, b)
    total += cur_hi - cur_lo
    return total / (hi_range - lo_range)


def matched(peaks, mz, k):
    if len(mz) == 0 or len(peaks) == 0:
        return 0
    sig = np.maximum(.0025, peaks * 12e-6)
    pos = np.searchsorted(mz, peaks)
    best = np.full(len(peaks), np.inf)
    for d in (-1, 0):
        j = np.clip(pos + d, 0, len(mz) - 1)
        best = np.minimum(best, np.abs(mz[j] - peaks))
    return int((best <= k * sig).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    split = Split("val")
    root = paths.data()
    with np.load(root / "scores/val.npz") as v:
        val = {k: v[k] for k in ("labels", "keys", "sodium", "mist_balanced", "mist_whiten", "forward2_cv", "forward2")}
    with np.load(root / "scores/val_oof.npz") as o:
        oof = {k: o[k] for k in o.files}
    with np.load(root / "scores/val_fold_plan.npz") as plan:
        fold_ids = plan["fold_ids"]
    y, keys = val["labels"], val["keys"]
    top = oof["shortlist"]
    inside = (top & y).any(1)
    ids = [r["identifier"] for r in split.metadata]
    case_row = ids.index(CASE)
    rng = np.random.default_rng(2612)
    eligible = np.flatnonzero(inside & ~val["sodium"])
    rows = np.sort(rng.choice(eligible, size=min(a.queries, len(eligible)), replace=False))
    if case_row not in rows:
        rows = np.sort(np.r_[rows[:-1], case_row])
    lib = BondLibrary(root / "libraries/val/bonds")
    pairs = PairLibrary(root / "libraries/val/pairs")
    obs = split.observations()
    rt = np.load(paths.MODELS / "rate_table.npz")
    model = M.load(paths.MODELS / "forward_two_bond_seed1051.pt", rt, 1051, True)

    # 1-2: hypothesis load and match counts (numpy, peak m/z against hypothesis m/z = neutral mass + proton).
    stats = {kind: {"target": {2: [], 5: []}, "others": {2: [], 5: []}, "target_minus_others": {2: [], 5: []},
                    "peaks": []} for kind in ("measured", "offset", "integer")}
    load = {"single_masses": [], "two_masses": [], "union_masses": [], "cover5_single": [], "cover5_union": [],
            "cover2_single": [], "cover2_union": []}
    rng_peaks = np.random.default_rng(2613)
    offsets = {}
    for r in rows:
        peaks, prec = peak_table(split, r)
        cells = np.flatnonzero(top[r])
        mols = lib.index(split.pool[r, cells])
        hyps = {}
        for c, mi in zip(cells, mols):
            s1 = hyp_mz(lib.mass, lib.hyp, mi, prec)
            s2 = hyp_mz(pairs.mass, pairs.off, mi, prec)
            u = np.union1d(s1, s2)
            hyps[c] = u
            load["single_masses"].append(len(s1))
            load["two_masses"].append(len(s2))
            load["union_masses"].append(len(u))
            for k in (2, 5):
                load[f"cover{k}_single"].append(coverage(s1, prec, k))
                load[f"cover{k}_union"].append(coverage(u, prec, k))
        tcell = int(np.flatnonzero(y[r])[0])
        for kind in stats:
            shift = decoy_offsets(kind, len(peaks), rng_peaks)
            offsets[(kind, r)] = shift
            pk = np.sort(peaks + shift)
            stats[kind]["peaks"].append(len(pk))
            for k in (2, 5):
                t = matched(pk, hyps[tcell], k)
                others = [matched(pk, hyps[c], k) for c in cells if c != tcell]
                stats[kind]["target"][k].append(t)
                stats[kind]["others"][k].append(float(np.mean(others)) if others else np.nan)
                stats[kind]["target_minus_others"][k].append(t - (float(np.mean(others)) if others else 0.))
    out = {"queries": int(len(rows)), "candidates_scored": int(top[rows].sum()),
           "sample": "seeded sample of [M+H]+ validation queries whose out-of-fold shortlist keeps the target",
           "hypothesis_load": {k: dict(mean=float(np.mean(v)), median=float(np.median(v))) for k, v in load.items()}}
    match = {}
    for kind, s in stats.items():
        n = np.array(s["peaks"], float)
        match[kind] = dict(mean_peaks=float(n.mean()))
        for k in (2, 5):
            t, o, d = (np.array(s[x][k], float) for x in ("target", "others", "target_minus_others"))
            match[kind][f"{k}sigma"] = dict(
                target_mean=float(t.mean()), others_mean=float(np.nanmean(o)),
                target_share_of_peaks=float((t / np.maximum(n, 1)).mean()),
                others_share_of_peaks=float(np.nanmean(o / np.maximum(n, 1))),
                target_minus_others_mean=float(d.mean()),
                target_minus_others_ci=metrics.bootstrap_ci(d, keys[rows]))
    out["match_counts"] = match

    # 3: two-cut forward score on measured and decoy peaks; stage 2 refitted out of fold with each score.
    spec, col = np.nonzero(top[rows])
    spec = rows[spec]
    mol = lib.index(split.pool[spec, col])
    precursor, centers, sigma, weight = obs
    forward = {}
    for kind in ("measured", "offset", "integer"):
        c2 = centers.copy()
        for r in rows:
            n = int((weight[r] > 0).sum())
            sh = offsets[(kind, r)]
            # centers are sorted by mass and only scored peaks carry weight: the order matches peak_table's.
            pk, _ = peak_table(split, r)
            order = np.argsort(pk)
            c2[r, :n] = centers[r, :n] + sh[order][:n] if len(sh) == n else centers[r, :n]
        o = (precursor, c2, sigma, weight)
        f = np.full(top.shape, -np.inf, np.float32)
        for start in range(0, len(spec), 4096):
            b = slice(start, start + 4096)
            bundle = pair_bundle(spec[b], mol[b], split.conditions, o, lib, pairs)
            f[spec[b], col[b]] = M.score_bundle([model], bundle, lib, pairs)
        forward[kind] = f
    stored = np.where(top, val["forward2_cv"], -np.inf)
    out["measured_matches_stored_scores_max_abs"] = float(np.abs(forward["measured"][spec, col] - stored[spec, col]).max())
    from twoexpert.validation import stage2_oof
    sub = {k: v[rows] for k, v in val.items()}
    shortlists = np.zeros((3, len(rows), top.shape[1]), bool)
    for i in range(3):
        shortlists[i] = top[rows]  # each row's own out-of-fold shortlist; stage 2 is refitted out of fold
    scores = {}
    for kind, f in forward.items():
        fa = f[rows]
        h_alone = metrics.hit1(np.where(top[rows], fa, -np.inf), y[rows])
        s2 = stage2_oof(sub, fold_ids[rows], shortlists, fa)
        h_casc = metrics.hit1(s2, y[rows])
        scores[kind] = dict(two_cut_alone_on_shortlist=metrics.summary(h_alone, keys[rows]),
                            cascade_stage2=metrics.summary(h_casc, keys[rows]), hits=h_casc, alone=h_alone)
    mist_only = stage2_oof(sub, fold_ids[rows], shortlists, np.zeros_like(forward["measured"][rows]), channels=(0, 1))
    h_mist = metrics.hit1(mist_only, y[rows])
    out["forward_scores"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("hits", "alone")} for k, v in scores.items()}
    out["forward_scores"]["mist_only_stage2"] = metrics.summary(h_mist, keys[rows])
    out["forward_scores"]["chance_on_shortlist"] = float((1 / top[rows].sum(1)).mean())
    out["contrasts"] = {
        "measured_minus_offset_cascade": metrics.contrast(scores["measured"]["hits"], scores["offset"]["hits"], keys[rows]),
        "measured_minus_integer_cascade": metrics.contrast(scores["measured"]["hits"], scores["integer"]["hits"], keys[rows]),
        "offset_minus_mist_only_cascade": metrics.contrast(scores["offset"]["hits"], h_mist, keys[rows]),
        "integer_minus_mist_only_cascade": metrics.contrast(scores["integer"]["hits"], h_mist, keys[rows])}

    # 4: the illustrated case.
    peaks, prec = peak_table(split, case_row)
    tcell = int(np.flatnonzero(y[case_row])[0])
    rival = int(np.argmax(np.where(np.isfinite(oof["stage1"][case_row]), oof["stage1"][case_row], -np.inf)))
    case = {}
    rng_case = np.random.default_rng(2614)
    for name, cell in (("reference", tcell), ("stage1_winner", rival)):
        mi = lib.index(split.pool[case_row, [cell]])[0]
        s1 = hyp_mz(lib.mass, lib.hyp, mi, prec)
        u = np.union1d(s1, hyp_mz(pairs.mass, pairs.off, mi, prec))
        rec = dict(hypothesis_masses_single=int(len(s1)), hypothesis_masses_all=int(len(u)),
                   coverage5_all=coverage(u, prec, 5), coverage2_all=coverage(u, prec, 2),
                   measured={f"{k}sigma": matched(np.sort(peaks), u, k) for k in (2, 5)},
                   measured_single_only={f"{k}sigma": matched(np.sort(peaks), s1, k) for k in (2, 5)})
        for kind in ("offset", "integer"):
            draws = [[matched(np.sort(peaks + decoy_offsets(kind, len(peaks), rng_case)), u, k) for k in (2, 5)]
                     for _ in range(50)]
            rec[kind] = {"2sigma_mean": float(np.mean([d[0] for d in draws])),
                         "5sigma_mean": float(np.mean([d[1] for d in draws]))}
        case[name] = rec
    case["peaks"] = int(len(peaks))
    out["case"] = case
    (paths.RESULTS / "chance_matches.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
