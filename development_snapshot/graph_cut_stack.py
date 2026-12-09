"""Listwise stacker over existing graph-cut, fragment and finalist channels, top-64 rerank.

Candidates are the top-K of the reference score S (incumbent + single-bond density). A
rank:ndcg model re-scores only that list; candidates outside it keep their S order below it.
"""
import argparse
import json
import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np
import xgboost as xgb

from graph_cut_gate import GATE
from graph_cut_likelihood import OUT, RESULTS, incumbent, interval, topk
from round8_evaluate import ROOT, WORK, digest, load, normalized, official, tied

K = 64
SEED = 1061
STACK = WORK / "graph_cut_stack10"
REPORT = RESULTS / "graph_cut_stack_validation.json"
EXACT = RESULTS / "graph_cut_stack_exact.json"
MODEL = ROOT / "references/graph_cut_stack.ubj"
PARAMS = {"objective": "rank:ndcg", "eta": 0.05, "max_depth": 6, "min_child_weight": 20,
          "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 6, "seed": SEED}
ROUNDS = 400
CHANNELS = ("inc", "delta", "fragl", "fragi", "graph", "ring")
FEATURES = ([f"{c}" for c in CHANNELS] + [f"{c}_minus_list_max" for c in CHANNELS]
            + ["S", "rank", "S_minus_max_S", "valid_count", "peaks", "top_covers", "frac_cover", "condition"])


def channels(split, valid):
    gate = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    ring = json.loads((RESULTS/"graph_cut_ring_validation.json").read_text())
    fl = json.loads((RESULTS/"fragment_likelihood_validation.json").read_text())
    fi = json.loads((RESULTS/"fragment_intensity_validation.json").read_text())
    p = WORK/"finalist9"/split
    graph, _ = normalized(OUT/f"{split}.npy", valid, gate["floor"])
    S = incumbent(split, valid) + gate["weight"]*graph
    out = dict(inc=np.load(p/"incumbent.npy"), delta=np.load(p/"delta.npy"))
    out["fragl"], _ = normalized(WORK/"fragment_likelihood"/f"{split}.npy", valid, fl["floor"])
    out["fragi"], _ = normalized(WORK/"fragment_intensity"/f"{split}.npy", valid, fi["floor"])
    out["graph"] = graph
    out["ring"], _ = normalized(WORK/"graph_cut_ring10"/f"{split}.npy", valid, ring["floor"])
    out["S"] = S
    return out


def design(split, valid, y):
    ch = channels(split, valid)
    S = ch["S"]
    order = np.argsort(-S, axis=1, kind="stable")[:, :K]
    keep = np.take_along_axis(valid, order, 1)
    cols = np.where(keep, order, -1)
    safe = np.where(keep, order, 0)

    def take(a):
        return np.where(keep, np.take_along_axis(a, safe, 1), np.nan).astype(np.float32)

    n, k = keep.shape
    feats = []
    raw = {c: take(ch[c]) for c in CHANNELS}
    for c in CHANNELS:
        feats.append(raw[c])
    for c in CHANNELS:
        feats.append(raw[c] - np.nanmax(raw[c], axis=1, keepdims=True))
    s = take(S)
    feats.append(s)
    feats.append(np.broadcast_to(np.arange(k, dtype=np.float32), (n, k)).copy())
    feats.append(s - np.nanmax(s, axis=1, keepdims=True))
    feats.append(np.broadcast_to(valid.sum(1, keepdims=True).astype(np.float32), (n, k)).copy())

    gate = np.load(GATE/f"{split}_features.npz")
    for name in ("peaks", "top_covers", "frac_cover", "condition"):
        v = np.asarray(gate[name], np.float32)
        feats.append(np.broadcast_to(v[:, None], (n, k)).copy())
    X = np.stack(feats, axis=-1).astype(np.float32)
    assert X.shape[-1] == len(FEATURES), (X.shape, len(FEATURES))
    assert np.isfinite(X[keep]).all()
    lab = np.take_along_axis(y, safe, 1) & keep
    return X, keep, cols, lab, S


def build(split):
    STACK.mkdir(parents=True, exist_ok=True)
    _, y, valid, keys = load(split)
    X, keep, cols, lab, S = design(split, valid, y)
    recall = float(lab.any(1).mean())
    path = STACK/f"{split}_design.npz"
    np.savez(path, X=X, keep=keep, cols=cols, lab=lab, keys=keys)
    print(split, "recall@K", recall, "rows", len(y), "features", X.shape, "sha256", digest(path), flush=True)


def dmatrix(X, keep, lab, rows):
    sub = keep[rows]
    qid = np.repeat(np.flatnonzero(rows), keep.sum(1)[rows])
    return xgb.DMatrix(X[rows][sub], label=lab[rows][sub].astype(np.float32), qid=qid)


def scatter(S, keep, cols, pred, rows):
    final = S.copy()
    smax = S.max(1)
    idx_r, idx_k = np.nonzero(keep & rows[:, None])
    values = smax[idx_r] + 100 + pred
    final[idx_r, cols[idx_r, idx_k]] = values
    return final


def validate():
    _, y, valid, keys = load("val")
    d = np.load(STACK/"val_design.npz")
    X, keep, cols, lab = d["X"], d["keep"], d["cols"], d["lab"]
    S = channels("val", valid)["S"]
    n = len(y)
    final = np.full(S.shape, -np.inf, np.float64)
    folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    for fold in folds:
        held = np.isin(keys, fold)
        booster = xgb.train(PARAMS, dmatrix(X, keep, lab, ~held), ROUNDS)
        pred = booster.predict(dmatrix(X, keep, lab, held))
        assert len(pred) == keep[held].sum()
        part = scatter(S, keep, cols, pred, held)
        final[held] = part[held]
    top1 = tied(final, y)
    ref = tied(S, y)
    gain = top1 - ref
    _, inv = np.unique(keys, return_inverse=True)
    macro = float((np.bincount(inv, weights=gain) / np.bincount(inv)).mean())
    record = dict(K=K, seed=SEED, rounds=ROUNDS, params=PARAMS, features=FEATURES,
                  recall_at_K=float(lab.any(1).mean()), spectra=n,
                  reference_top1=float(ref.mean()), oof_top1=float(top1.mean()),
                  oof_top5=float(topk(final, y, 5).mean()), oof_top20=float(topk(final, y, 20).mean()),
                  reference_top5=float(topk(S, y, 5).mean()), reference_top20=float(topk(S, y, 20).mean()),
                  gain=float(gain.mean()), gain_95=interval(gain, keys), macro_gain=macro,
                  macro_gain_95=interval(gain, keys, True))
    record["adopt"] = bool(record["gain"] >= .003 and record["gain_95"][0] > 0 and record["macro_gain"] > 0)
    booster = xgb.train(PARAMS, dmatrix(X, keep, lab, np.ones(n, bool)), ROUNDS)
    booster.save_model(MODEL)
    record["model_sha256"] = digest(MODEL)
    REPORT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


# ---------------------------------------------------------------------------------------------
# B2b (pre-registered 2026-11-25, before any blend result was seen). Diagnosis of B2: one
# molecule with 548 validation spectra (PWAOOJDMFUQOKB) produced -251 of fold 1's -371 net hits
# because the stacker *replaced* a correct reference order. B2b blends instead:
#     final = S + lam * pred,  lam in BLEND (0 = keep the reference),
# with lam chosen by nested cross-validation inside each outer training split, so the held
# molecules never influence their own lam. Same features, params, rounds and folds as B2.
# Gate unchanged: gain >= 0.3 pts, paired lower endpoint > 0, molecule-macro gain > 0.
BLEND = (0., .0625, .125, .25, .5, 1., 2.)
BLEND_REPORT = RESULTS / "graph_cut_stack_blend_validation.json"
BLEND_EXACT = RESULTS / "graph_cut_stack_blend_exact.json"
BLEND_MODEL = ROOT / "references/graph_cut_stack_blend.ubj"


def blended(S, keep, cols, pred, rows, lam):
    out = S.copy()
    r, k = np.nonzero(keep & rows[:, None])
    out[r, cols[r, k]] += lam * pred
    return out


def fit_predict(X, keep, lab, train, test):
    booster = xgb.train(PARAMS, dmatrix(X, keep, lab, train), ROUNDS)
    return booster.predict(dmatrix(X, keep, lab, test))


def validate_blend():
    _, y, valid, keys = load("val")
    d = np.load(STACK/"val_design.npz")
    X, keep, cols, lab = d["X"], d["keep"], d["cols"], d["lab"]
    S = channels("val", valid)["S"]
    folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    masks = [np.isin(keys, f) for f in folds]
    final = np.full(S.shape, -np.inf)
    chosen, inner_curves, outer = [], [], []
    for i, held in enumerate(masks):
        inner = [m for j, m in enumerate(masks) if j != i]
        curve = np.zeros(len(BLEND))
        for a, b in ((0, 1), (1, 0)):
            pred = fit_predict(X, keep, lab, inner[a], inner[b])
            curve += np.array([tied(blended(S, keep, cols, pred, inner[b], lam), y)[inner[b]].sum()
                               for lam in BLEND])
        lam = BLEND[int(curve.argmax())]
        chosen.append(lam)
        inner_curves.append((curve / sum(m.sum() for m in inner)).tolist())
        pred = fit_predict(X, keep, lab, ~held, held)
        outer.append(pred)
        final[held] = blended(S, keep, cols, pred, held, lam)[held]
        print("outer fold", i, "lam", lam, "inner curve", [round(c, 4) for c in inner_curves[-1]], flush=True)
    top1, ref = tied(final, y), tied(S, y)
    gain = top1 - ref
    _, inv = np.unique(keys, return_inverse=True)
    macro = float((np.bincount(inv, weights=gain) / np.bincount(inv)).mean())
    big = keys == np.unique(keys)[np.bincount(inv).argmax()]  # fixed after the 2026-11-25 run, which mislabeled this
    record = dict(design="B2b blend, nested lam", blend_grid=BLEND, fold_lams=chosen, inner_curves=inner_curves,
                  K=K, seed=SEED, rounds=ROUNDS, params=PARAMS, features=FEATURES, spectra=len(y),
                  reference_top1=float(ref.mean()), oof_top1=float(top1.mean()),
                  reference_top5=float(topk(S, y, 5).mean()), oof_top5=float(topk(final, y, 5).mean()),
                  reference_top20=float(topk(S, y, 20).mean()), oof_top20=float(topk(final, y, 20).mean()),
                  gain=float(gain.mean()), gain_95=interval(gain, keys), macro_gain=macro,
                  macro_gain_95=interval(gain, keys, True),
                  rescued=int((gain > 0).sum()), lost=int((gain < 0).sum()),
                  largest_molecule=dict(spectra=int(big.sum()), net_hits=float(gain[big].sum())),
                  gain_without_largest_molecule=float(gain[~big].mean()))
    record["adopt"] = bool(record["gain"] >= .003 and record["gain_95"][0] > 0 and macro > 0)
    # lam for the single paper run: the out-of-fold curve over all validation (outer predictions).
    curve = np.zeros(len(BLEND))
    for held, pred in zip(masks, outer):
        curve += np.array([tied(blended(S, keep, cols, pred, held, lam), y)[held].sum() for lam in BLEND])
    record["oof_curve"] = (curve / len(y)).tolist()
    record["paper_lam"] = BLEND[int(curve.argmax())]
    booster = xgb.train(PARAMS, dmatrix(X, keep, lab, np.ones(len(y), bool)), ROUNDS)
    booster.save_model(BLEND_MODEL)
    record["model_sha256"] = digest(BLEND_MODEL)
    BLEND_REPORT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


def paper_blend():
    rec = json.loads(BLEND_REPORT.read_text())
    assert rec["adopt"], "B2b failed its validation gate; the paper stage is not run"
    assert digest(BLEND_MODEL) == rec["model_sha256"]
    assert not BLEND_EXACT.exists(), "paper stage already ran once"
    _, y, valid, keys = load("paper")
    d = np.load(STACK/"paper_design.npz")
    X, keep, cols = d["X"], d["keep"], d["cols"]
    S = channels("paper", valid)["S"]
    booster = xgb.Booster(); booster.load_model(BLEND_MODEL)
    rows = np.ones(len(y), bool)
    pred = booster.predict(xgb.DMatrix(X[keep], qid=np.repeat(np.arange(len(y)), keep.sum(1))))
    final = blended(S, keep, cols, pred, rows, rec["paper_lam"])
    base = incumbent("paper", valid)
    old, ref, new = official(base, y, valid), official(S, y, valid), official(final, y, valid)
    assert old.sum(0).tolist() == [11288, 14656, 15721]
    d1 = new[:, 0] - old[:, 0]
    record = dict(spectra=len(y), lam=rec["paper_lam"], incumbent_counts=old.sum(0).tolist(),
                  reference_counts=ref.sum(0).tolist(), counts=new.sum(0).tolist(),
                  metrics=new.mean(0).tolist(), gain95_vs_incumbent=interval(d1, keys),
                  macro_gain95_vs_incumbent=interval(d1, keys, True),
                  rescued=int((d1 > 0).sum()), lost=int((d1 < 0).sum()))
    BLEND_EXACT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build-val", "validate", "build-paper", "paper",
                                          "validate-blend", "paper-blend"])
    action = parser.parse_args().stage
    {"build-val": lambda: build("val"), "validate": validate,
     "build-paper": lambda: build("paper"), "validate-blend": validate_blend,
     "paper-blend": paper_blend}[action]()
