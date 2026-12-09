"""Fit a candidate-library graph prior on training molecules unseen by the round-eight prior."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import xgboost as xgb
from chem_neighbors8 import features as original_features
from round8_evaluate import ROOT, WORK, CACHE, FREEZE, load, channel, tied, digest

OUT = WORK / "set9"
MODEL = ROOT / "references/set9.ubj"
RECORD = ROOT / "results/set9_freeze.json"
PREVIOUS = ROOT / "references/chemical_neighbors8.ubj"
SEED = 931


def read(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r")


def booster(path):
    obj = xgb.Booster(params={"nthread": 1})
    obj.load_model(path)
    return obj


def graph(packed, previous):
    # Canonical reduction order and inclusive neighborhood ties keep outputs independent
    # of the supplied order. Excluding the diagonal leaves duplicate molecules intact.
    raw = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    order = np.argsort(raw, kind="stable")
    packed = packed[order]
    original = original_features(packed)
    old = previous.inplace_predict(original, predict_type="margin")
    n = len(old)
    bits = np.unpackbits(packed, axis=1)
    bits = bits[:, bits.any(0)].astype(np.float32)
    card = bits.sum(1).clip(1)
    freq = bits.mean(0)
    cols = [old, old-old.mean(), old.max()-old, old-np.median(old)]
    for weighted in (False,True):
        weighted_bits = bits * (.06 + freq) ** (-.5) if weighted else bits
        norms = weighted_bits.sum(1)
        intersect = weighted_bits @ bits.T
        sim = intersect / (norms[:,None] + norms - intersect).clip(.001)
        np.fill_diagonal(sim, -1.)
        for limit in (3,12):
            k = max(1, min(n-1,limit))
            cutoff = np.partition(sim,n-k,axis=1)[:,n-k]
            edge = (sim >= cutoff[:,None]).astype(np.float32)
            if n == 1:
                edge.fill(1)
                sim.fill(1)
            degree = edge.sum(1).clip(1)
            reciprocal = edge * edge.T
            near = edge / degree[:,None]
            closeness = np.einsum("ij,ij->i",near,sim)
            indegree = edge.sum(0)
            mean_dist = np.maximum(.001,1-closeness)
            local = near @ mean_dist
            nearest_old = np.max(np.where(edge,old[None,:],-np.inf),axis=1)
            cols.extend([closeness, indegree/k, reciprocal.sum(1)/degree,
                         (mean_dist/(local+.001)).clip(0,12), near@indegree/k,
                         old - near @ old, old-nearest_old, near@card/card])
            # Fraction of a structure's features absent from its nearest neighbors.
            neighborhood = near @ bits
            observed = (neighborhood > .0001).astype(np.float32)
            cols.extend([1 - np.einsum("ij,ij->i",bits,observed)/card,
                         np.einsum("ij,ij->i",bits,neighborhood >= .5)/card,
                         np.einsum("ij,ij->i",1-bits,neighborhood > .85)/card])
        sim = np.maximum(sim,0)
        # A local density score normalizes by the other structures' densities.
        for power in (3,8):
            kernel = sim**power
            volume = kernel.sum(1)
            row_norm = kernel / volume[:,None].clip(1e-8)
            cols.extend([np.log1p(volume), np.log1p(volume)-row_norm@np.log1p(volume),
                         row_norm@old, np.sqrt(np.maximum(row_norm@(old*old)-(row_norm@old)**2,0))])
    extra = np.column_stack(cols).astype(np.float64)
    centered = extra-extra.mean(0)
    x = np.column_stack((original, extra, centered/extra.std(0).clip(.0003))).astype(np.float32)
    reverse = np.argsort(order)
    return x[reverse], old[reverse]


def make_design():
    query = np.unique(read(CACHE,"query_ids")[read(CACHE,"folds")==0])
    _, first = np.unique(read(CACHE,"inchikeys")[read(CACHE,"query_molecule_indices")[query]],return_index=True)
    # The first 4,000 trained the reference predictor.
    queries = np.random.default_rng(825).permutation(query[first])[4000:]
    offsets = read(CACHE,"candidate_offsets")
    ids = read(CACHE,"candidate_indices")
    positive = read(CACHE,"candidate_positive")
    packed = read(CACHE,"fingerprints_packed")
    previous = booster(PREVIOUS)
    widths = np.minimum(np.diff(offsets)[queries],25)
    use = widths >= 2
    queries,widths = queries[use], widths[use]
    state = np.random.default_rng(SEED)
    rows = int(widths.sum())
    design = None
    prior = np.empty(rows,np.float32)
    log_sampling = np.zeros(rows,np.float32)
    target = np.zeros(rows,np.float32)
    start = 0
    for step, q in enumerate(queries):
        a,b = offsets[q:q+2]
        packed_pool = packed[ids[a:b]]
        x,old = graph(packed_pool,previous)
        if step == 0:
            design = np.lib.format.open_memmap(OUT/"train_features.npy", mode="w+",
                                               dtype=np.float32, shape=(rows,x.shape[1]))
        y = positive[a:b]
        neg = np.flatnonzero(~y)
        assert y.sum() == 1
        # The reference model's highest-scoring decoys are always included.
        # Uniform decoys represent the remaining list with their inverse sampling weights.
        shuffle = state.permutation(neg)
        ranked = shuffle[np.argsort(-old[shuffle], kind="stable")]
        hard,rest = ranked[:12],ranked[12:]
        random = state.choice(rest,size=min(12,len(rest)),replace=False)
        selected = np.r_[np.flatnonzero(y),hard,random]
        end = start + len(selected)
        design[start:end] = x[selected]
        prior[start:end] = old[selected]
        target[start] = 1.
        if len(random):
            log_sampling[end-len(random):end] = np.log(len(rest)/len(random))
        start = end
        if step%2000 == 0:
            print("prepared",step,"/",len(queries),"training pools",flush=True)
    assert start == rows
    design.flush()
    np.savez(OUT/"train.npz", prior=prior, log_sampling=log_sampling, y=target, widths=widths)


def train():
    x = read(OUT,"train_features")
    with np.load(OUT/"train.npz") as data:
        y, bounds, prior, log_sampling = (data[k] for k in ("y","widths","prior","log_sampling"))
    starts = np.r_[0,np.cumsum(bounds)[:-1]]
    m = xgb.QuantileDMatrix(x, label=y, base_margin=prior, max_bin=96, nthread=2)
    def listwise(pred, dmatrix):
        logits = pred + log_sampling
        logits -= np.repeat(np.maximum.reduceat(logits,starts),bounds)
        exp = np.exp(logits)
        prob = exp / np.repeat(np.add.reduceat(exp,starts),bounds)
        return prob-y, (2*prob*(1-prob)).clip(.0003)
    model = xgb.train(dict(objective="reg:squarederror",base_score=0.,max_depth=5,
                           max_bin=96,min_child_weight=6,eta=.075,reg_lambda=4.,
                           subsample=.9,colsample_bytree=.8,tree_method="hist",nthread=2,seed=SEED),
                      m,num_boost_round=270,obj=listwise)
    model.save_model(MODEL)
    print("trained",len(bounds),"molecules",len(x),"candidate rows",flush=True)


def tie_duplicates(packed_pool, values):
    # set9 sees only fingerprints, so identical fingerprints must score identically. Float32
    # neighbourhood sums otherwise let duplicates' order move tree splits (up to 0.0058 seen).
    raw = np.ascontiguousarray(packed_pool).view(np.dtype((np.void, packed_pool.shape[1]))).ravel()
    _, inv = np.unique(raw, return_inverse=True)
    return (np.bincount(inv, weights=values) / np.bincount(inv))[inv].astype(np.float32)


def score(split, record_path=RECORD):
    if split == "paper":
        record = json.loads(record_path.read_text())
        assert digest(MODEL)==record["model_sha256"] and digest(PREVIOUS)==record["previous_sha256"]
        assert digest(Path(__file__))==record["source_sha256"]
        folder = WORK/"paper_table3"
        packed, pools = read(folder,"fp"),read(folder,"pool")
    else:
        from chem_density8 import fold_data
        packed, pools = fold_data("val")
    grouped = {}
    for i, row in enumerate(pools):
        grouped.setdefault(row.tobytes(), []).append(i)
    previous, model = booster(PREVIOUS), booster(MODEL)
    delta = np.zeros(pools.shape, dtype=np.float32)
    for step, ix in enumerate(grouped.values()):
        ids = pools[ix[0]]
        ids = ids[ids>=0]
        x,old = graph(packed[ids],previous)
        values = tie_duplicates(packed[ids], model.inplace_predict(x,predict_type="margin"))
        if step%500 == 0:
            perm = np.random.default_rng(SEED+step).permutation(len(ids))
            other,prev = graph(packed[ids[perm]],previous)
            # Duplicate fingerprints keep their input order under the stable sort, so float32
            # neighbourhood sums differ slightly between orders (up to ~2e-4 relative seen in
            # the density features). The invariance that matters is the model's output.
            permuted = tie_duplicates(packed[ids[perm]], model.inplace_predict(other, predict_type="margin"))
            np.testing.assert_allclose(permuted, values[perm], rtol=0, atol=1e-3)
            np.testing.assert_allclose(prev, old[perm], rtol=1e-5, atol=1e-6)
        delta[ix,:len(ids)] = values
        if step%1000 == 0:
            print("scored",split,step,"/",len(grouped),flush=True)
    assert np.isfinite(delta).all()
    np.save(OUT/(split+"_delta.npy"),delta)


def select():
    config = json.loads(FREEZE.read_text())
    scores,labels,valid,keys = load("val")
    for name,w in config["choices"].items():
        if w:
            scores += w * channel(name,"val",valid,config["floors"])
    diff = read(OUT,"val_delta")
    old_prior = channel("neighborhood","val",valid,config["floors"])
    weights = [0.,.25,.5,.75,1.,1.5,2.]
    hits = np.stack([tied(scores+w*diff,labels) for w in weights])
    _, group = np.unique(keys,return_inverse=True)
    count = np.bincount(group)
    macro = np.array([(np.bincount(group,weights=h)/count).mean() for h in hits])
    rng = np.random.default_rng(337)
    splits = np.array_split(rng.permutation(len(count)), 3)
    choices, fold_scores = [], []
    oof = np.empty(len(keys))
    for held in splits:
        v = np.isin(group,held)
        old_m = np.array([(np.bincount(group[~v],weights=h[~v],minlength=len(count))[np.unique(group[~v])]/count[np.unique(group[~v])]).mean() for h in hits])
        i = np.argmax(.75*hits[:,~v].mean(1)+.25*old_m)
        choices.append(weights[i])
        oof[v] = hits[i,v]
        fold_scores.append(float((oof[v]-hits[0,v]).mean()))
    i = np.argmax(.75*hits.mean(1)+.25*macro)
    standalone = np.where(valid,old_prior+weights[i]*diff,-np.inf)
    deltas = np.bincount(group,weights=oof-hits[0])
    rng = np.random.default_rng(932)
    boot = []
    for _ in range(3000):
        r = rng.integers(len(count),size=len(count))
        boot.append(deltas[r].sum()/count[r].sum())
    with np.load(OUT/"train.npz") as f:
        ntrain, nrows = len(f["widths"]), len(f["y"])
    result = dict(training_pools=ntrain,training_sampled_candidates=nrows,weights=weights,
                  uniform=hits.mean(1).tolist(),molecule_macro=macro.tolist(),chosen=weights[i],
                  oof_weights=choices,oof=float(oof.mean()),oof_gains=fold_scores,
                  oof_macro_gain=float((deltas/count).mean()),oof_paired95=np.quantile(boot,[.025,.975]).tolist(),
                  structural_prior_uniform=float(tied(standalone,labels).mean()),
                  model_sha256=digest(MODEL),previous_sha256=digest(PREVIOUS),
                  source_sha256=digest(Path(__file__)),val_delta_sha256=digest(OUT/"val_delta.npy"))
    RECORD.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


# ---------------------------------------------------------------------------------------------
# Rebased on the current incumbent (pre-registered 2026-11-25, before val_delta was scored).
# The original select() measured set9 against the Round 8 freeze. The current incumbent is
# finalist9 (whose incumbent.npy is the frozen Round 8 score, including the neighbourhood prior
# that set9 corrects) + finalist9 delta + fragment likelihood + fragment intensity: 64.30% on
# Table 3. set9's output is a correction to that prior, so it is added as `incumbent + w * delta`.
# Weight: project-standard molecule folds (seed 337 over unique keys), per-spectrum tied top-1,
# grid below. Gate: OOF gain >= 0.3 pts, paired molecule-cluster lower endpoint > 0,
# molecule-macro gain > 0. The paper stage runs once, only if the gate passes.
INC_RECORD = ROOT / "results/set9_incumbent_validation.json"
INC_EXACT = ROOT / "results/set9_incumbent_exact.json"
INC_GRID = (0., .125, .25, .5, .75, 1., 1.5, 2.)


def select_incumbent():
    from graph_cut_likelihood import incumbent, interval, topk
    _, y, valid, keys = load("val")
    base = incumbent("val", valid)
    diff = np.load(OUT/"val_delta.npy")
    assert diff.shape == valid.shape and not np.any(diff[~valid]) and np.isfinite(diff).all()
    hits = np.stack([tied(base+w*diff, y) for w in INC_GRID])
    folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    oof, picks = np.empty(len(y)), []
    for fold in folds:
        held = np.isin(keys, fold)
        j = int(hits[:, ~held].mean(1).argmax())
        picks.append(INC_GRID[j])
        oof[held] = hits[j, held]
    gain = oof - hits[0]
    _, inv = np.unique(keys, return_inverse=True)
    macro = float((np.bincount(inv, weights=gain)/np.bincount(inv)).mean())
    w = INC_GRID[int(hits.mean(1).argmax())]
    result = dict(base="finalist9 + delta + fragment likelihood + fragment intensity (64.30% on Table 3)",
                  grid=INC_GRID, grid_top1=hits.mean(1).tolist(), fold_weights=picks, weight=w,
                  incumbent_top1=float(hits[0].mean()), oof_top1=float(oof.mean()),
                  gain=float(gain.mean()), gain_95=interval(gain, keys), macro_gain=macro,
                  macro_gain_95=interval(gain, keys, True),
                  rescued=int((gain > 0).sum()), lost=int((gain < 0).sum()),
                  top5=[float(topk(base, y, 5).mean()), float(topk(base+w*diff, y, 5).mean())],
                  top20=[float(topk(base, y, 20).mean()), float(topk(base+w*diff, y, 20).mean())],
                  model_sha256=digest(MODEL), previous_sha256=digest(PREVIOUS),
                  source_sha256=digest(Path(__file__)), val_delta_sha256=digest(OUT/"val_delta.npy"))
    result["adopt"] = bool(result["gain"] >= .003 and result["gain_95"][0] > 0 and macro > 0)
    INC_RECORD.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def paper_incumbent():
    from graph_cut_likelihood import incumbent, interval
    from round8_evaluate import official
    rec = json.loads(INC_RECORD.read_text())
    assert rec["adopt"], "set9 failed its validation gate on the incumbent; the paper stage is not run"
    assert not INC_EXACT.exists(), "paper stage already ran once"
    score("paper", INC_RECORD)
    _, y, valid, keys = load("paper")
    base = incumbent("paper", valid)
    diff = np.load(OUT/"paper_delta.npy")
    assert diff.shape == valid.shape and not np.any(diff[~valid])
    old, new = official(base, y, valid), official(base+rec["weight"]*diff, y, valid)
    assert old.sum(0).tolist() == [11288, 14656, 15721]
    d = new[:, 0] - old[:, 0]
    record = dict(spectra=len(y), weight=rec["weight"], baseline_counts=old.sum(0).tolist(),
                  counts=new.sum(0).tolist(), metrics=new.mean(0).tolist(), gain95=interval(d, keys),
                  macro_gain95=interval(d, keys, True), rescued=int((d > 0).sum()), lost=int((d < 0).sum()))
    INC_EXACT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","train","val","select","develop","paper",
                                     "select-incumbent","paper-incumbent"])
    action = p.parse_args().action
    if action == "select-incumbent":
        select_incumbent(); raise SystemExit
    if action == "paper-incumbent":
        OUT.mkdir(parents=True,exist_ok=True); paper_incumbent(); raise SystemExit
    OUT.mkdir(parents=True,exist_ok=True)
    if action in ("prepare","develop"):
        make_design()
    if action in ("train","develop"):
        train()
    if action in ("val","develop"):
        score("val")
    if action in ("select","develop"):
        select()
    if action=="paper":
        score("paper")
