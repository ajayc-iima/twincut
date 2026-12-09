"""Checks requested by the 9 December 2026 referee report (all from stored, frozen scores; CPU only).

  python scripts/revision_checks.py            -> results/revision_checks.json

Sections (keys of the output):
  single_cut_stage2   Cascade with a single-cut stage 2 on every cohort (report M2). Stage-2 weights for the
                      single-cut channel are fitted on validation exactly as the frozen two-cut stage 2 was (on the
                      out-of-fold stage-1 shortlists that retain the target), then applied unchanged to test and
                      the external cohorts. Validation values are out of fold.
  test_per_molecule   Molecule-weighted Hit@1 on the formula-known test lists (report M7).
  reweighting         Validation reweighted to each external cohort's covariate cells, with the Kish effective
                      sample size and molecule-bootstrap intervals (report M3 ii).
  massbank_energy     MassBank collision energies by recorded unit (normalised % vs eV), from the raw library
                      strings in reference/massbank_collision_energy.tsv, with shortlist recall and conditional
                      reranking accuracy per stratum (report M3 i, iii).
  error_strata        Hit@1, shortlist recall and accuracy given a shortlisted target by peak count and precursor
                      m/z on every cohort (report M3 iii).
  calibration         Raw and recalibrated confidence: ECE, Brier score and mean overconfidence with molecule-
                      bootstrap intervals (report M6). Calibrators are fitted on out-of-fold validation only.

Every analysis of the test lists, MassBank, GNPS and fresh GNPS here is a further, non-registered look at data whose
registered results were already known. None changes a model or a fusion weight. See results/PREREGISTRATIONS.md.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoexpert import fusion, metrics, paths  # noqa: E402
from evaluate import bundle  # noqa: E402

MODEL = json.loads((paths.MODELS / "fusion.json").read_text())
EXTERNAL = ("massbank", "gnps", "gnps_fresh")
COHORTS = ("test",) + EXTERNAL
BOOT = 2000
THREADS = 4


def masked_softmax(s):
    finite = np.isfinite(s)
    z = np.where(finite, s, -np.inf)
    z = z - z.max(1, keepdims=True)
    e = np.where(finite, np.exp(z), 0.)
    return e / e.sum(1, keepdims=True)


def load(name):
    d = bundle(name)
    if name == "test":
        d["primary"] = np.ones(len(d["labels"]), bool)
    return d


def run_cascade(d, stage2_weights=None, stage2_forward=None):
    """Frozen stage 1 and shortlist; stage 2 with the frozen weights (two-cut) or the given weights and channel."""
    valid = np.isfinite(d["mist_balanced"])
    model = MODEL
    if stage2_weights is not None:
        model = json.loads(json.dumps(MODEL))
        model["stage2"]["weights"] = stage2_weights["weights"]
        model["stage2"]["floors"] = stage2_weights["floors"]
    forward = d["forward2"] if stage2_forward is None else stage2_forward

    def f2(top):
        assert np.array_equal(np.isfinite(d["forward2"]), top), "stored shortlist differs from the recomputed one"
        return np.where(top, forward, -np.inf)
    return fusion.apply_frozen(model, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"], valid, f2)


def fit_stage2(d, forward):
    """Stage-2 weights fitted on all validation spectra whose stored out-of-fold shortlist retains the target."""
    top = np.isfinite(d["forward2"])
    inside = (top & d["labels"]).any(1)
    X, floors = fusion.features(d["mist_balanced"], d["mist_whiten"], np.where(top, forward, -np.inf), top)
    W = fusion.fit(X.astype(np.float32)[inside], top[inside], d["labels"][inside], d["sodium"][inside], d["keys"][inside])
    return dict(weights=W.tolist(), floors=floors)


def hits_from(scores, labels, top=None):
    h = metrics.hit1(scores, labels)
    if top is not None:
        h = np.where((top & labels).any(1), h, 0.)
    return h


def single_cut_stage2(val):
    from twoexpert.validation import stage2_oof
    out = {}
    y, keys = val["labels"], val["keys"]
    with np.load(paths.data() / "scores/val_oof.npz") as oof:
        oof = {k: oof[k] for k in oof.files}
    with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
        fold_ids, scores = plan["fold_ids"], plan["scores"]
    shortlists = np.array([fusion.shortlist(s.astype(np.float64)) for s in scores])
    top = oof["shortlist"]
    h_stage1 = metrics.hit1(oof["stage1"].astype(np.float64), y)
    h_two = hits_from(oof["final"], y, top)
    h_single_1051 = hits_from(oof["single"], y, top)
    single_mean = stage2_oof(val, fold_ids, shortlists, val["forward1"])
    h_single_mean = hits_from(single_mean, y, top)
    out["validation_out_of_fold"] = dict(
        stage1=metrics.summary(h_stage1, keys, val["sodium"]),
        cascade_two_cut=metrics.summary(h_two, keys, val["sodium"]),
        cascade_single_cut_seed1051=metrics.summary(h_single_1051, keys, val["sodium"]),
        cascade_single_cut_three_seed_mean=metrics.summary(h_single_mean, keys, val["sodium"]),
        two_minus_single_seed1051=metrics.contrast(h_two, h_single_1051, keys),
        two_minus_single_three_seed_mean=metrics.contrast(h_two, h_single_mean, keys),
        single_seed1051_minus_stage1=metrics.contrast(h_single_1051, h_stage1, keys),
        single_three_seed_mean_minus_stage1=metrics.contrast(h_single_mean, h_stage1, keys),
        two_minus_stage1=metrics.contrast(h_two, h_stage1, keys))
    # All-validation stage-2 fits. The two-cut refit checks the procedure against the frozen weights.
    w_two = fit_stage2(val, val["forward2"])
    w_single = fit_stage2(val, val["forward1"])
    out["stage2_weights"] = dict(
        single_cut_three_seed_mean=w_single,
        two_cut_refit=w_two,
        two_cut_refit_max_abs_weight_difference_to_frozen=float(
            np.abs(np.array(w_two["weights"]) - np.array(MODEL["stage2"]["weights"])).max()))
    for name in COHORTS:
        d = load(name)
        p = d["primary"]
        s1, top, _, final = run_cascade(d)
        _, _, _, final_single = run_cascade(d, w_single, d["forward1"])
        y, k, na = d["labels"][p], d["keys"][p], d["sodium"][p]
        hs = {"stage1": metrics.hit1(s1, d["labels"])[p], "cascade_two_cut": metrics.hit1(final, d["labels"])[p],
              "cascade_single_cut": metrics.hit1(final_single, d["labels"])[p]}
        out[name] = dict(
            shortlist_recall=float((top & d["labels"]).any(1)[p].mean()),
            **{key: metrics.summary(v, k, na) for key, v in hs.items()},
            two_minus_single=metrics.contrast(hs["cascade_two_cut"], hs["cascade_single_cut"], k),
            single_minus_stage1=metrics.contrast(hs["cascade_single_cut"], hs["stage1"], k),
            two_minus_stage1=metrics.contrast(hs["cascade_two_cut"], hs["stage1"], k))
        if na.any() and (~na).any():
            out[name]["two_minus_single_protonated"] = metrics.contrast(
                hs["cascade_two_cut"][~na], hs["cascade_single_cut"][~na], k[~na])
            out[name]["two_minus_single_sodiated"] = metrics.contrast(
                hs["cascade_two_cut"][na], hs["cascade_single_cut"][na], k[na])
    return out


def test_per_molecule():
    d = load("test")
    s1, top, _, final = run_cascade(d)
    y, k, na = d["labels"], d["keys"], d["sodium"]
    cos = metrics.hit1(np.where(np.isfinite(d["mist_cosine"]), d["mist_cosine"], -np.inf), y)
    return dict(cascade=metrics.summary(metrics.hit1(final, y), k, na),
                stage1=metrics.summary(metrics.hit1(s1, y), k, na),
                mist_cosine=metrics.summary(cos, k, na),
                cascade_minus_mist_cosine=metrics.contrast(metrics.hit1(final, y), cos, k),
                shortlist_recall=float((top & y).any(1).mean()))


# ---------------------------------------------------------------- reweighting with intervals (report M3 ii)
def reweighting():
    import review3_checks as r3
    from stratify import bands
    ref = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    cache = {}
    for name in ("val",) + EXTERNAL:
        d = bundle(name)
        p = d.get("primary", np.ones(len(d["labels"]), bool))
        h = {"cascade": r3.cascade_hits(name, d), "stack40": ref[f"{name}_stack40"].astype(np.float64)}
        m, l = bands(d)
        inst, ce = r3.covariates(name)
        cache[name] = ({k: v[p] for k, v in h.items()}, m[p], l[p], inst[p], ce[p], d["keys"][p])
    hv, mv, lv, iv, cv, kv = cache["val"]
    out = {}
    rng = np.random.default_rng(1051)
    _, inv_v = np.unique(kv, return_inverse=True)
    rows_v = [np.flatnonzero(inv_v == i) for i in range(inv_v.max() + 1)]
    for covars in ("mass_length", "mass_length_instrument_energy"):
        def cells(m, l, i, c):
            base = m * 10 + l
            return base if covars == "mass_length" else ((base * 2 + i) * 5 + c)
        cell_v = cells(mv, lv, iv, cv)
        for name in EXTERNAL:
            he, me, le, ie, ce_, ke = cache[name]
            cell_e = cells(me, le, ie, ce_)

            def estimate(cell_v_s, hv_s, cell_e_s):
                w = np.zeros(len(cell_v_s))
                covered = 0.
                for c in np.unique(cell_e_s):
                    src = cell_v_s == c
                    if src.any():
                        target = (cell_e_s == c).mean()
                        w[src] = target / src.sum()
                        covered += target
                est = {k: float((w * v).sum() / w.sum()) for k, v in hv_s.items()}
                est["difference"] = est["cascade"] - est["stack40"]
                return est, covered, float(w.sum() ** 2 / (w ** 2).sum())
            point, covered, ess = estimate(cell_v, hv, cell_e)
            _, inv_e = np.unique(ke, return_inverse=True)
            rows_e = [np.flatnonzero(inv_e == i) for i in range(inv_e.max() + 1)]
            boot = []
            for _ in range(500):
                iv_ = np.concatenate([rows_v[j] for j in rng.integers(len(rows_v), size=len(rows_v))])
                ie_ = np.concatenate([rows_e[j] for j in rng.integers(len(rows_e), size=len(rows_e))])
                est, _, _ = estimate(cell_v[iv_], {k: v[iv_] for k, v in hv.items()}, cell_e[ie_])
                boot.append([est["cascade"], est["stack40"], est["difference"]])
            q = np.quantile(np.array(boot), [.025, .975], axis=0)
            out[f"{covars}:{name}"] = dict(
                external_share_covered=covered, kish_effective_sample_size=ess, validation_spectra=int(len(cell_v)),
                cascade=point["cascade"], cascade_ci=q[:, 0].tolist(), stack40=point["stack40"],
                stack40_ci=q[:, 1].tolist(), difference=point["difference"], difference_ci=q[:, 2].tolist(),
                observed_external=dict(cascade=float(he["cascade"].mean()), stack40=float(he["stack40"].mean())))
    return out


# ---------------------------------------------------------------- MassBank energy units (report M3 i)
def energy_unit(raw):
    s = raw.strip().lower()
    if "ramp" in s or "-" in s.replace(" ", "")[1:] or "," in s:
        return "ramped or stepped"
    if "%" in s or "nce" in s or "nominal" in s:
        return "normalised (%)"
    if "ev" in s or s.endswith("v"):
        return "eV"
    return "no unit"


def massbank_energy():
    d = load("massbank")
    s1, top, _, final = run_cascade(d)
    y, keys = d["labels"], d["keys"]
    h = metrics.hit1(final, y)
    inside = (top & y).any(1)
    rows = {r["identifier"]: r for r in csv.DictReader(
        open(paths.REFERENCE / "massbank_collision_energy.tsv", encoding="utf8"), delimiter="\t")}
    meta = {r["identifier"]: r for r in csv.DictReader(
        open(paths.REFERENCE / "massbank_queries.tsv", encoding="utf8"), delimiter="\t")}
    ids = [str(i) for i in d["identifiers"]]
    unit = np.array([energy_unit(rows[i]["raw_collision_energy"]) for i in ids])
    inst = np.array([meta[i]["instrument"] for i in ids])
    ce = np.array([float(meta[i]["collision_energy"]) for i in ids])
    model_bin = np.array([">=51" if c >= 51 else "31-51" if c >= 31 else "16-31" if c >= 16 else "<16" for c in ce])

    def block(mask):
        return dict(spectra=int(mask.sum()), molecules=int(len(np.unique(keys[mask]))),
                    hit1=float(h[mask].mean()), hit1_ci=metrics.bootstrap_ci(h[mask], keys[mask]),
                    shortlist_recall=float(inside[mask].mean()),
                    hit1_given_shortlisted=float(h[mask & inside].mean()) if (mask & inside).any() else None)
    out = {"by_instrument_and_unit": {}, "model_bin_by_unit": {}, "orbitrap_normalised_by_value": {},
           "qtof_ev_by_value": {}}
    for i in np.unique(inst):
        for u in np.unique(unit):
            m = (inst == i) & (unit == u)
            if m.sum():
                out["by_instrument_and_unit"][f"{i} / {u}"] = block(m)
    for b in ("<16", "16-31", "31-51", ">=51"):
        out["model_bin_by_unit"][b] = {u: int(((model_bin == b) & (unit == u)).sum()) for u in np.unique(unit)}
    nce = (inst == "Orbitrap") & (unit == "normalised (%)")
    for lo, hi in ((0, 31), (31, 61), (61, 100), (100, 1e9)):
        m = nce & (ce >= lo) & (ce < hi)
        if m.sum():
            out["orbitrap_normalised_by_value"][f"[{lo},{hi})"] = block(m)
    ev = (inst == "QTOF") & np.isin(unit, ["eV", "no unit"])
    for lo, hi in ((0, 16), (16, 31), (31, 51), (51, 1e9)):
        m = ev & (ce >= lo) & (ce < hi)
        if m.sum():
            out["qtof_ev_by_value"][f"[{lo},{hi})"] = block(m)
    out["all"] = block(np.ones(len(h), bool))
    return out


# ---------------------------------------------------------------- error strata (report M3 iii)
def peak_counts(name):
    """Retained peaks below precursor - 1.5 Da (the peaks the forward model scores)."""
    if name == "val":
        from twoexpert.data import Split
        s = Split("val")
        out = []
        for i, pk in enumerate(s.peaks):
            prec = float(s.metadata[i]["precursor_mz"])
            pk = np.asarray(pk)
            ok = np.isfinite(pk).all(1) & (pk[:, 0] > 0) & (pk[:, 1] > 0)
            out.append(int((ok & (pk[:, 0] < prec - 1.5)).sum()))
        return np.array(out)
    counts = []
    with open(paths.data() / f"queries/{name}.jsonl", encoding="utf8") as f:
        for line in f:
            q = json.loads(line)
            mz = np.asarray(q["mzs"], float)
            counts.append(int((mz < q["precursor_mz"] - 1.5).sum()))
    return np.array(counts)


def error_strata():
    out = {}
    for name in ("val",) + EXTERNAL:
        d = bundle(name)
        y, keys = d["labels"], d["keys"]
        if name == "val":
            with np.load(paths.data() / "scores/val_oof.npz") as oof:
                top, final = oof["shortlist"], oof["final"]
            h = hits_from(final, y, top)
            p = np.ones(len(y), bool)
        else:
            _, top, _, final = run_cascade(d)
            h = metrics.hit1(final, y)
            p = d["primary"]
        inside = (top & y).any(1)
        try:
            pc = peak_counts(name)
        except Exception as exc:  # noqa: BLE001
            pc = None
            out.setdefault("notes", []).append(f"{name}: peak counts unavailable ({exc})")
        strata = {}
        mass = d["precursor"]
        groups = [(f"precursor m/z {lo}-{hi}", (mass >= lo) & (mass < hi)) for lo, hi in
                  ((0, 200), (200, 300), (300, 400), (400, 500), (500, 2000))]
        if pc is not None and len(pc) == len(y):
            groups += [(f"peaks {lo}-{hi}", (pc >= lo) & (pc <= hi)) for lo, hi in
                       ((0, 4), (5, 9), (10, 19), (20, 39), (40, 61))]
        for label, m in groups:
            m = m & p
            if m.sum() < 20:
                continue
            strata[label] = dict(spectra=int(m.sum()), hit1=float(h[m].mean()),
                                 shortlist_recall=float(inside[m].mean()),
                                 hit1_given_shortlisted=float(h[m & inside].mean()) if (m & inside).any() else None)
        if pc is not None and len(pc) == len(y):
            strata["median_peaks"] = float(np.median(pc[p]))
        strata["all"] = dict(spectra=int(p.sum()), hit1=float(h[p].mean()), shortlist_recall=float(inside[p].mean()),
                             hit1_given_shortlisted=float(h[p & inside].mean()))
        out[name] = strata
    return out


# ---------------------------------------------------------------- calibration (report M6)
def confidence_features(s1, final):
    """Per query: raw confidence and features that can estimate whether the target survived stage 1."""
    p2 = masked_softmax(final)
    conf = p2.max(1)
    srt = np.sort(np.where(np.isfinite(final), final, -np.inf), 1)[:, ::-1]
    margin = np.where(np.isfinite(srt[:, 1]), srt[:, 0] - srt[:, 1], 10.)
    p1 = masked_softmax(s1)
    top = np.isfinite(final)
    retained = np.clip((p1 * top).sum(1), 1e-6, 1 - 1e-6)
    ent1 = -(np.where(p1 > 0, p1 * np.log(np.clip(p1, 1e-12, 1)), 0.)).sum(1)
    n = np.isfinite(s1).sum(1)
    c = np.clip(conf, 1e-6, 1 - 1e-6)
    X = np.stack([np.log(c / (1 - c)), np.minimum(margin, 10.), np.log(retained / (1 - retained)), ent1,
                  np.log(n)], 1)
    return conf, X


def ece(conf, hit, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def calib_metrics(conf, hit, keys, resamples=BOOT, seed=1051):
    def stats(c, h):
        return np.array([ece(c, h, 10), ece(c, h, 5), float(((c - h) ** 2).mean()), float(c.mean() - h.mean())])
    point = stats(conf, hit)
    _, inv = np.unique(keys, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    boot = np.array([stats(conf[ix], hit[ix]) for ix in
                     (np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
                      for _ in range(resamples))])
    q = np.quantile(boot, [.025, .975], 0)
    names = ("ece10", "ece5", "brier", "overconfidence")
    return {n: dict(value=float(point[i]), ci=q[:, i].tolist()) for i, n in enumerate(names)}


def calibration():
    from sklearn.linear_model import LogisticRegression
    val = bundle("val")
    with np.load(paths.data() / "scores/val_oof.npz") as oof:
        s1v, finalv, topv = oof["stage1"].astype(np.float64), oof["final"], oof["shortlist"]
    yv, kv = val["labels"], val["keys"]
    hv = hits_from(finalv, yv, topv)
    confv, Xv = confidence_features(s1v, finalv)
    nav = val["sodium"].astype(float)[:, None]
    Xv = np.hstack([Xv, nav])
    # Out-of-fold calibrators on validation (same molecule folds as the fusion). "platt" and "logistic" model the
    # tie-credited hit directly. "retention" models only whether the target survived stage 1 and multiplies the raw
    # stage-2 confidence by that probability; it does not refit the stage-2 softmax.
    inside_v = (topv & yv).any(1).astype(float)
    kinds = (("platt", [0], hv), ("logistic", list(range(Xv.shape[1])), hv), ("retention", [2, 3, 4, 5], inside_v))

    def fit_kind(X, target, cols):
        m = LogisticRegression(C=1e3, max_iter=2000)
        return m.fit(np.vstack([X[:, cols]] * 2), np.repeat([0, 1], len(target)),
                     sample_weight=np.concatenate([1 - target, target]))

    def predict(kind, m, cols, X, conf):
        p = m.predict_proba(X[:, cols])[:, 1]
        return conf * p if kind == "retention" else p
    oofp = {k: np.zeros(len(hv)) for k, _, _ in kinds}
    for fold in fusion.folds(kv):
        held = np.isin(kv, fold)
        for kind, cols, target in kinds:
            m = fit_kind(Xv[~held], target[~held], cols)
            oofp[kind][held] = predict(kind, m, cols, Xv[held], confv[held])
    final_models = {kind: (fit_kind(Xv, target, cols), cols) for kind, cols, target in kinds}
    out = {"features": ["logit(raw confidence)", "stage-2 top-two logit margin (capped at 10)",
                        "logit(stage-1 softmax mass inside the shortlist)", "stage-1 softmax entropy",
                        "log list length", "sodium adduct"],
           "logistic_coefficients": final_models["logistic"][0].coef_.ravel().tolist(),
           "platt_coefficients": final_models["platt"][0].coef_.ravel().tolist() +
           final_models["platt"][0].intercept_.tolist()}
    out["val_out_of_fold"] = {"raw": calib_metrics(confv, hv, kv),
                              "platt": calib_metrics(oofp["platt"], hv, kv),
                              "logistic": calib_metrics(oofp["logistic"], hv, kv),
                              "retention": calib_metrics(oofp["retention"], hv, kv),
                              "mean_hit1": float(hv.mean())}
    for name in EXTERNAL:
        d = load(name)
        p = d["primary"]
        s1, top, _, final = run_cascade(d)
        h = metrics.hit1(final, d["labels"])[p]
        conf, X = confidence_features(s1, final)
        X = np.hstack([X, d["sodium"].astype(float)[:, None]])[p]
        conf = conf[p]
        k = d["keys"][p]
        res = {"raw": calib_metrics(conf, h, k), "mean_hit1": float(h.mean())}
        rel = {}
        for kind, (m, cols) in final_models.items():
            c = predict(kind, m, cols, X, conf)
            res[kind] = calib_metrics(c, h, k)
            edges = np.linspace(0, 1, 6)
            idx = np.clip(np.digitize(c, edges[1:-1]), 0, 4)
            rel[kind] = [dict(bin=int(b), spectra=int((idx == b).sum()), mean_confidence=float(c[idx == b].mean()),
                              hit1=float(h[idx == b].mean())) for b in range(5) if (idx == b).any()]
            order = np.argsort(-c, kind="stable")
            res[f"{kind}_hit1_at_20pct_coverage"] = float(h[order[:int(round(.2 * len(h)))]].mean())
        order = np.argsort(-conf, kind="stable")
        res["raw_hit1_at_20pct_coverage"] = float(h[order[:int(round(.2 * len(h)))]].mean())
        res["reliability_recalibrated"] = rel
        # How much of the raw overconfidence comes from queries whose target missed the shortlist?
        inside = (top & d["labels"]).any(1)[p]
        res["raw_overconfidence_if_misses_removed"] = float(conf[inside].mean() - h[inside].mean())
        res["shortlist_miss_share"] = float(1 - inside.mean())
        res["mean_raw_confidence_on_misses"] = float(conf[~inside].mean())
        out[name] = res
    return out


def main():
    import torch
    torch.set_num_threads(THREADS)
    which = sys.argv[1:] or ["single_cut_stage2", "test_per_molecule", "reweighting", "massbank_energy",
                             "error_strata", "calibration"]
    target = paths.RESULTS / "revision_checks.json"
    out = json.loads(target.read_text()) if target.exists() else {}
    val = bundle("val")
    for key in which:
        print("running", key, flush=True)
        out[key] = single_cut_stage2(val) if key == "single_cut_stage2" else globals()[key]()
        target.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in which}, indent=1)[:20000])


if __name__ == "__main__":
    main()
