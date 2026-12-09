"""Test graph fragmentation on fixed panels of experimentally measured validation isomers."""
import json

import numpy as np
from graph_cut_likelihood import (GRID, ION, RESULTS, WORK, Library, batch_features, cache, interval,
                                  measurements, metadata, panel_groups, parameters, score_pairs)


def normalize(x):
    return (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True).clip(.05)


def hit(scores, target):
    win = scores == scores.max(1, keepdims=True)
    return win[np.arange(len(target)), target]/win.sum(1)


def formula_interval(gain, molecules, formulas):
    # Keep all competitors on the same panel together in each bootstrap draw.
    _, first, inv = np.unique(molecules,return_index=True,return_inverse=True)
    macro_gain = np.bincount(inv,weights=gain)/np.bincount(inv)
    if not np.array_equal(formulas,formulas[first][inv]):
        raise ValueError("A measured identity belongs to multiple formula panels.")
    return interval(macro_gain,formulas[first])


def explain(lib, params, obs, r, ids, target):
    mols = lib.index(ids)
    n, x = batch_features(np.array([r]), mols[None], *lib.arrays, *obs)
    c, _, centers, _, weights = obs
    rates, backgrounds = params
    terms = np.zeros((2, centers.shape[1]))
    for rate, bg in zip(rates[:, c[r]], backgrounds[:, c[r]]):
        norm = n[0] @ rate
        signal = x[0] @ rate
        ratio = np.where(norm[:,None]>0,bg+(1-bg)*signal/norm[:,None].clip(1e-12),1.)
        terms += np.log(ratio)*weights[r]/len(rates)
    contrast = terms[target]-terms[1-target]
    peak = int(contrast.argmax())
    if contrast[peak]<=0 or not weights[r,peak]:
        return None
    matched = []
    for m in mols[[target, 1-target]]:
        lo, hi = lib.offsets[m:m+2]
        mass = lib.mass[lo:hi]
        if len(mass):
            i = np.argmin(abs(mass-centers[r,peak]))
            matched.append(dict(predicted_mz=float(mass[i]+ION[c[r]//10]), kind=int(lib.kind[lo+i])))
        else:
            matched.append(None)
    return dict(measured_mz=float(centers[r,peak]+ION[c[r]//10]), nearest_target_then_rival=matched,
                weighted_log_density_margin=float(contrast.sum()), peak_contribution=float(contrast[peak]))


def main():
    lib = Library("panel")
    rows, *obs = measurements("val")
    mol, _, panels = panel_groups("val", rows)
    params = parameters()
    fp = cache("fingerprints_packed")
    mist = np.load(WORK/"mist_v2_val_prob.npy", mmap_mode="r")
    with np.load(WORK/"views8/val/inputs.npz") as data:
        order = data["order"]
    records = []
    meta = metadata("val")
    illustration = None
    swap = []
    rng = np.random.default_rng(1051)
    for formula, group in sorted(panels.items()):
        if len(group) < 2:
            continue
        ix = np.concatenate(list(group.values()))
        ids = np.array([mol[g[0]] for g in group.values()])
        target = np.repeat(np.arange(len(group)), [len(g) for g in group.values()])
        bits = np.unpackbits(fp[ids], axis=1).astype("f")
        bits /= np.linalg.norm(bits, axis=1, keepdims=True).clip(1e-8)
        baseline = normalize(mist[order[ix]] @ bits.T)
        graph = score_pairs(np.repeat(ix, len(ids)), np.tile(lib.index(ids), len(ix)),
                            *lib.arrays, *obs, *params).mean(1).reshape(len(ix), len(ids))
        graph = normalize(graph)
        hits = np.stack([hit(baseline+w*graph, target) for w in GRID], axis=1)
        graph_hits = hit(graph, target)
        if illustration is None and len(ids) == 2:
            for j in np.flatnonzero((hits[:,0]==0) & (graph_hits==1) & (hits[:,-1]==1)):
                case = explain(lib, params, obs, ix[j], ids, target[j])
                if case and case["nearest_target_then_rival"][0] and abs(
                        case["nearest_target_then_rival"][0]["predicted_mz"]-case["measured_mz"]) < .005:
                    case.update(formula=formula, spectrum=meta[ix[j]]["identifier"], adduct=meta[ix[j]]["adduct"],
                                target_smiles=meta[ix[j]]["smiles"],
                                rival_smiles=meta[list(group.values())[1-target[j]][0]]["smiles"])
                    illustration=case
                    break
        records.append((np.repeat(formula, len(ix)), ids[target], hits, graph_hits))
        # Match by adduct, instrument and collision-energy bin within formula.
        # Sample donor identity uniformly, then one of its acquisitions.
        for j, r in enumerate(ix):
            allowed = (obs[0][ix] == obs[0][r]) & (target != target[j])
            if allowed.any():
                other = rng.choice(np.unique(target[allowed]))
                k = rng.choice(np.flatnonzero(allowed & (target == other)))
                swapped = hit(graph[k:k+1], target[j:j+1])[0]
                swap.append((ids[target[j]], graph_hits[j], swapped))
    formulas, molecules, hits, graph_hits = map(np.concatenate, zip(*records))
    _, inv = np.unique(molecules, return_inverse=True)
    counts = np.bincount(inv)
    w = 1/counts[inv]
    pred = np.empty(len(hits))
    chosen = []
    for fold in np.array_split(np.random.default_rng(337).permutation(np.unique(formulas)), 3):
        held = np.isin(formulas, fold)
        best = np.average(hits[~held], weights=w[~held], axis=0).argmax()
        pred[held] = hits[held, best]
        chosen.append(GRID[best])
    s = np.array(swap)
    k, inverse = np.unique(s[:, 0], return_inverse=True)
    sw = 1/np.bincount(inverse)[inverse]
    gain = pred-hits[:, 0]
    result = dict(spectra=len(hits), molecules=len(counts), formulas=len(np.unique(formulas)),
                  baseline="MIST cosine", formula_held_out_weights=chosen,
                  baseline_macro=np.average(hits[:, 0], weights=w), graph_macro=np.average(graph_hits, weights=w),
                  combined_macro=np.average(pred, weights=w), macro_gain=np.average(gain, weights=w),
                  macro_gain_95=interval(gain, molecules, macro=True),
                  formula_clustered_macro_gain_95=formula_interval(gain,molecules,formulas),
                  combined_micro=pred.mean(), baseline_micro=hits[:, 0].mean(), illustrative_rescue=illustration,
                  swap=dict(spectra=len(s), molecules=len(k), graph_macro=np.average(s[:, 1], weights=sw),
                            swapped_graph_macro=np.average(s[:, 2], weights=sw),
                            matched_minus_swapped_95=interval(s[:, 1]-s[:, 2], s[:, 0], macro=True)))
    (RESULTS/"graph_cut_panel.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
