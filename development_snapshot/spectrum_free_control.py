"""Audit controls requested for MassSpecGym v1.5: a spectrum-masked system and similarity strata.

masked      Fits the best combination of every cached spectrum-free channel (Round 8 neighbourhood
            prior, its set9 correction, the structure-only decoy prior) on molecule-grouped
            validation folds, then scores it once on the published Table 3 lists. The gap to the
            spectral incumbent is the part of the headline that needs the measured spectrum.
similarity  Maximum Tanimoto similarity (4096-bit Morgan) of each query molecule to every
            training-split query molecule, and top-1 of the frozen systems per similarity band,
            including the audit's "exclude >= 0.7" view. Only re-slices frozen scores.
"""
import argparse
import json
import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

from graph_cut_likelihood import OUT as GRAPH, incumbent, interval
from round8_evaluate import CACHE, RESULTS, WORK, load, normalized, official, tied

MASKED = RESULTS / "spectrum_free_control.json"
SIMILARITY = RESULTS / "similarity_strata.json"
SET_GRID = (0., .5, 1., 1.5, 2.)
STRUCT_GRID = (0., .25, .5, 1., 2.)
BANDS = (0., .4, .55, .7, 1.0001)


def free_channels(split, valid):
    nb = np.load(WORK/"density8/neighbors"/f"{split}.npy").astype(float)
    s9 = np.load(WORK/"set9"/f"{split}_delta.npy").astype(float)
    if split == "val":
        sp = np.load(RESULTS/"structure_prior_v2_full_val.scores.npz")["scores"].astype(float)
    else:
        sp = np.load(WORK/"paper_table3/structure_prior_v2.npy").astype(float)
    out = []
    for a in (nb, s9, sp):
        a = np.where(valid, np.nan_to_num(a, nan=0.), 0.)
        assert a.shape == valid.shape and np.isfinite(a).all()
        out.append(a)
    return out


def combine(chans, valid, a, b):
    nb, s9, sp = chans
    return np.where(valid, nb + a*s9 + b*sp, -np.inf)


def masked():
    _, y, valid, keys = load("val")
    chans = free_channels("val", valid)
    grid = [(a, b) for a in SET_GRID for b in STRUCT_GRID]
    hits = np.stack([tied(combine(chans, valid, a, b), y) for a, b in grid])
    folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    oof, picks = np.empty(len(y)), []
    for fold in folds:
        held = np.isin(keys, fold)
        j = int(hits[:, ~held].mean(1).argmax())
        picks.append(grid[j])
        oof[held] = hits[j, held]
    a, b = grid[int(hits.mean(1).argmax())]
    inc_val = tied(incumbent("val", valid), y)
    record = dict(channels=["neighbourhood prior (weight 1)", "set9 correction (a)", "structure prior (b)"],
                  grid=grid, fold_choices=picks, weight_set9=a, weight_structure=b,
                  val=dict(spectrum_free_oof_top1=float(oof.mean()), incumbent_top1=float(inc_val.mean()),
                           spectral_increment=float((inc_val-oof).mean()),
                           spectral_increment_95=interval(inc_val-oof, keys)))
    # Single Table 3 run of the frozen spectrum-free combination.
    _, y, valid, keys = load("paper")
    free = official(combine(free_channels("paper", valid), valid, a, b), y, valid)
    base = incumbent("paper", valid)
    inc = official(base, y, valid)
    assert inc.sum(0).tolist() == [11288, 14656, 15721]
    record["paper"] = dict(spectrum_free_counts=free.sum(0).tolist(), spectrum_free_metrics=free.mean(0).tolist(),
                           incumbent_counts=inc.sum(0).tolist(),
                           spectral_increment=float((inc[:, 0]-free[:, 0]).mean()),
                           spectral_increment_95=interval((inc[:, 0]-free[:, 0]).astype(float), keys),
                           supplied_order_note="The correct molecule is column 0 of every cached list; "
                                               "tied() shares tie credit and official() breaks ties away from column 0.")
    MASKED.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


def bits(packed):
    return np.unpackbits(np.asarray(packed), axis=1).astype(np.float32)


def max_similarity(query_fp, train_fp, chunk=4000):
    q = bits(query_fp)
    qn = q.sum(1)
    best = np.zeros(len(q), np.float32)
    for s in range(0, len(train_fp), chunk):
        t = bits(train_fp[s:s+chunk])
        inter = q @ t.T
        sim = inter / (qn[:, None] + t.sum(1)[None, :] - inter).clip(1)
        best = np.maximum(best, sim.max(1))
    return best


def training_fingerprints():
    fp = np.load(CACHE/"fingerprints_packed.npy", mmap_mode="r")
    folds = np.load(CACHE/"folds.npy"); qid = np.load(CACHE/"query_ids.npy")
    qmi = np.load(CACHE/"query_molecule_indices.npy")
    mols = np.unique(qmi[np.unique(qid[folds == 0])])
    return fp[np.sort(mols)]


def query_fingerprints(split):
    if split == "val":
        fp = np.load(CACHE/"fingerprints_packed.npy", mmap_mode="r")
        q = np.load(RESULTS/"mist_v2_cosine_full_val.scores.npz")["query_ids"]
        idx = np.load(CACHE/"query_molecule_indices.npy")[q]
        return np.asarray(fp[np.sort(np.unique(idx))]), np.searchsorted(np.sort(np.unique(idx)), idx)
    folder = WORK/"paper_table3"
    fp, target = np.load(folder/"fp.npy", mmap_mode="r"), np.load(folder/"target.npy")
    u, inv = np.unique(target, return_inverse=True)
    return np.asarray(fp[u]), inv


def systems(split, valid, y):
    base = incumbent(split, valid)
    rec = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    graph, _ = normalized(GRAPH/f"{split}.npy", valid, rec["floor"])
    s9 = np.load(WORK/"set9"/f"{split}_delta.npy")
    w9 = json.loads((RESULTS/"set9_incumbent_validation.json").read_text())["weight"]
    out = {"incumbent": base, "incumbent+graph": base + rec["weight"]*graph, "incumbent+set9": base + w9*s9}
    if MASKED.exists():
        m = json.loads(MASKED.read_text())
        out["spectrum_free"] = combine(free_channels(split, valid), valid, m["weight_set9"], m["weight_structure"])
    score = (lambda s: tied(s, y)) if split == "val" else (lambda s: official(s, y, valid)[:, 0].astype(float))
    return {k: score(v) for k, v in out.items()}


def similarity():
    train = training_fingerprints()
    record = dict(training_molecules=len(train), bands=BANDS)
    for split in ("val", "paper"):
        _, y, valid, keys = load(split)
        qfp, inv = query_fingerprints(split)
        sim = max_similarity(qfp, train)[inv]
        hits = systems(split, valid, y)
        band = np.digitize(sim, BANDS[1:-1])
        rows = []
        for k in range(len(BANDS)-1):
            m = band == k
            rows.append(dict(band=[BANDS[k], min(BANDS[k+1], 1.0)], spectra=int(m.sum()),
                             molecules=int(len(np.unique(keys[m]))),
                             top1={n: float(h[m].mean()) if m.any() else None for n, h in hits.items()}))
        low = sim < .7
        record[split] = dict(spectra=len(y), median_max_similarity=float(np.median(sim)), strata=rows,
                             excluding_ge_0_7=dict(spectra=int(low.sum()),
                                                   top1={n: float(h[low].mean()) for n, h in hits.items()}),
                             all=dict(top1={n: float(h.mean()) for n, h in hits.items()}))
        print(split, json.dumps(record[split], indent=1), flush=True)
    SIMILARITY.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["masked", "similarity"])
    {"masked": masked, "similarity": similarity}[p.parse_args().stage]()
