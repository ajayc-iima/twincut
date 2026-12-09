"""Fit and evaluate a normalized conditional spectrum density over latent graph cuts."""
import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict

# Generic ARM codegen also works on the Windows Snapdragon CPU.
os.environ.setdefault("NUMBA_CPU_NAME", "generic")
from numba import njit
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ion_response8 import conditions, cache
from round8_evaluate import CACHE, ROOT, WORK, RESULTS, load, normalized, tied, official, digest

OUT = WORK / "graph_cut10"
SEEDS = (1051, 1052, 1053)
KINDS = 30
GRID = (0., .125, .25, .5, 1., 2.)
ION = (1.00727647, 22.98922070)


class Library:
    def __init__(self, split, root=OUT):
        p = root / split
        with np.load(p / "index.npz") as index:
            self.ids, self.offsets = index["ids"], index["offsets"]
        self.mass = np.memmap(p / "mass.bin", "<f4", "r")
        self.kind = np.memmap(p / "kind.bin", "u1", "r")
        assert len(self.offsets) == 1 + len(self.ids)
        assert self.offsets[-1] == len(self.mass) == len(self.kind)

    def index(self, molecules):
        ix = self.ids.searchsorted(molecules)
        np.testing.assert_array_equal(self.ids[ix], molecules)
        return ix

    @property
    def arrays(self):
        return self.offsets, self.mass, self.kind


def measurements(split):
    rows = np.flatnonzero(cache("folds") == {"train":0, "val":1, "paper":2}[split])
    peaks = cache("peaks")[rows]
    precursor = peaks[:, 0, 0].copy()
    mz, intensity = peaks[:, 1:, 0], peaks[:, 1:, 1]
    weight = np.sqrt(intensity) * ((mz > 0) & (mz < precursor[:, None] - 1.5))
    weight /= weight.sum(1, keepdims=True).clip(1e-8)
    c = conditions(rows)
    centers = mz.astype(np.float64) - np.asarray(ION)[c // 10, None]
    sigma = np.maximum(.0025, mz * 12e-6)
    # Only retain occupied peaks. The boundary calculation assumes sorted centers.
    order = np.argsort(np.where(weight > 0, centers, np.inf), axis=1)
    return (rows, c, precursor, np.take_along_axis(centers, order, 1),
            np.take_along_axis(sigma, order, 1), np.take_along_axis(weight, order, 1))


@njit
def lower(masses, a, b, x):
    while a < b:
        mid = (a + b) // 2
        if masses[mid] < x:
            a = mid + 1
        else:
            b = mid
    return a


@njit
def fill_features(r, mol, offsets, mass, kind, c, precursor, centers, sigma, weight, counts, features):
    # A uniform background density is 1/window. Gaussian kernel values below
    # are relative to this density, giving a dimensionless likelihood ratio.
    width = precursor[r] - 1.5
    begin = offsets[mol]
    limit = lower(mass, begin, offsets[mol+1], width - ION[c[r] // 10])
    for a in range(begin, limit):
        counts[kind[a]] += 1
    for j in range(centers.shape[1]):
        if weight[r, j] == 0:
            break
        x, sd = centers[r, j], sigma[r, j]
        left = lower(mass, begin, limit, x - 5*sd)
        a = left
        while a < limit and mass[a] < x + 5*sd:
            d = (mass[a] - x) / sd
            features[j, kind[a]] += width * .39894228 / sd * math.exp(-.5*d*d)
            a += 1


@njit
def batch_features(rows, mols, offsets, mass, kind, c, precursor, centers, sigma, weight):
    features = np.zeros((len(rows), mols.shape[1], centers.shape[1], KINDS), np.float32)
    counts = np.zeros((len(rows), mols.shape[1], KINDS), np.float32)
    for i, r in enumerate(rows):
        for j, m in enumerate(mols[i]):
            if m >= 0:
                fill_features(r, m, offsets, mass, kind, c, precursor, centers, sigma,
                              weight, counts[i, j], features[i, j])
    return counts, features


class CutDensity(nn.Module):
    """Each condition controls cleavage, hydrogen transfer and unexplained peak rates."""
    def __init__(self):
        super().__init__()
        self.shared = nn.Parameter(torch.zeros(KINDS + 1))
        self.condition = nn.Embedding(20, 8)
        self.head = nn.Linear(8, KINDS + 1, bias=False)
        nn.init.normal_(self.head.weight, std=.02)

    def rates(self, c):
        p = self.shared + self.head(self.condition(c))
        return p[:, :-1].softmax(1), .02 + .96*p[:, -1].sigmoid()

    def forward(self, c, counts, features, weight):
        rate, background = self.rates(c)
        norm = (counts * rate[:, None]).sum(-1)
        matched = (features * rate[:, None, None]).sum(-1)
        bg = background[:, None, None]
        ratio = bg + (1 - bg) * matched / norm[:, :, None].clamp_min(1e-12)
        ratio = torch.where(norm[:, :, None] > 0, ratio, 1.)
        return (weight[:, None] * ratio.log()).sum(-1)


def metadata(split):
    with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["fold"] == split]


def panel_groups(split, rows):
    meta = metadata(split)
    query = cache("query_ids")[rows]
    mol = cache("query_molecule_indices")[query]
    key = cache("inchikeys")[mol]
    by_formula = defaultdict(dict)
    for i, r in enumerate(meta):
        if key[i].decode() == r["inchikey"][:14]:
            by_formula[r["formula"]].setdefault(key[i], []).append(i)
    return mol, query, by_formula


def training_panels(rows, lib):
    mol, query, by_formula = panel_groups("train", rows)
    with np.load(OUT / "rivals.npz") as d:
        rivals = dict(zip(d["queries"], d["selected"]))
    result = []
    for group in by_formula.values():
        panel = [mol[ix[0]] for ix in group.values()]
        for ix, target in zip(group.values(), panel):
            neg = set(panel) - {target}
            neg.update(int(m) for m in rivals[query[ix[0]]] if m >= 0)
            neg.discard(target)
            # One candidate can have multiple SMILES with the same connectivity.
            neg = np.array(sorted(neg), dtype=int)
            result.append((np.asarray(ix), lib.index([target])[0], lib.index(neg)))
    return result


def fit(library_root=OUT, model_type=CutDensity, checkpoint_prefix="graph_cut", context_builder=None):
    lib = Library("train",library_root)
    context = context_builder(lib) if context_builder is not None else None
    rows, *obs = measurements("train")
    panels = training_panels(rows, lib)
    print("train identities", len(panels), "with rivals", sum(len(n)>0 for _, _, n in panels), flush=True)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = model_type()
        opt = torch.optim.AdamW(model.parameters(), lr=.012)
        for epoch in range(4):
            sequence = rng.permutation(len(panels))
            loss_total = 0.
            for batch in np.array_split(sequence, math.ceil(len(sequence)/64)):
                selected = np.empty(len(batch), int)
                mols = np.full((len(batch), 6), -1, dtype=int)
                for j, b in enumerate(batch):
                    ix, target, neg = panels[b]
                    selected[j] = rng.choice(ix)
                    mols[j, 0] = target
                    k = min(5, len(neg))
                    mols[j, 1:k+1] = rng.choice(neg, k, replace=False)
                counts, features = batch_features(selected, mols, *lib.arrays, *obs)
                args = (torch.from_numpy(obs[0][selected]), torch.from_numpy(counts),
                        torch.from_numpy(features), torch.from_numpy(obs[-1][selected]))
                raw = model(*args) if context is None else model(*args, torch.from_numpy(context[mols.clip(0)]))
                logits = (raw/.35).masked_fill(torch.from_numpy(mols < 0), -torch.inf)
                # Listwise identification and generative likelihood on a real acquisition.
                loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long)) - .35*raw[:, 0].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_total += loss.item()*len(batch)
            print(seed, epoch+1, round(loss_total/len(sequence), 5), flush=True)
        torch.save(model.state_dict(), ROOT / f"references/{checkpoint_prefix}_{seed}.pt")


@njit
def score_pairs(rows, mols, offsets, mass, kind, c, precursor, centers, sigma, weight, rates, backgrounds):
    scores = np.zeros((len(rows), len(rates)), np.float32)
    counts = np.empty(KINDS, np.float32)
    feat = np.empty((centers.shape[1], KINDS), np.float32)
    for i in range(len(rows)):
        r, m = rows[i], mols[i]
        counts[:] = 0
        feat[:] = 0
        fill_features(r, m, offsets, mass, kind, c, precursor, centers, sigma, weight, counts, feat)
        for seed in range(len(rates)):
            rate = rates[seed, c[r]]
            norm = np.dot(counts, rate)
            bg = backgrounds[seed, c[r]]
            if norm == 0:
                continue
            for j in range(centers.shape[1]):
                if weight[r, j] == 0:
                    break
                density = bg + (1-bg)*np.dot(feat[j], rate)/norm
                scores[i, seed] += weight[r, j]*math.log(density)
    return scores


@torch.no_grad()
def parameters():
    rates, bg = [], []
    for s in SEEDS:
        m = CutDensity()
        m.load_state_dict(torch.load(ROOT / f"references/graph_cut_{s}.pt", weights_only=True))
        r, b = m.rates(torch.arange(20))
        rates.append(r.numpy())
        bg.append(b.numpy())
    return np.stack(rates), np.stack(bg)


def score(split):
    from likelihood8 import load_data
    _, entries, base, _, _, _ = load_data(split)
    lib = Library(split)
    _, *obs = measurements(split)
    params = parameters()
    output = np.full((len(SEEDS), *base.shape), -np.inf, np.float32)
    start = time.monotonic()
    pairs = 0
    for ix, ids in entries:
        n = len(ids)
        r = np.repeat(ix, n)
        m = np.tile(lib.index(ids), len(ix))
        s = score_pairs(r, m, *lib.arrays, *obs, *params)
        output[:, ix, :n] = s.T.reshape(len(SEEDS), len(ix), n)
        pairs += len(r)
    for seed, a in zip(SEEDS, output):
        assert np.array_equal(np.isfinite(a), np.isfinite(base))
        np.save(OUT / f"{split}_{seed}.npy", a)
    np.save(OUT / f"{split}.npy", output.mean(0))
    elapsed = time.monotonic()-start
    (OUT / f"{split}_profile.json").write_text(json.dumps(dict(seconds=elapsed, pairs=pairs, structures=len(lib.ids),
                                                               hypotheses=len(lib.mass))))
    print(split, pairs, "candidate-spectrum pairs in", round(elapsed, 1), "seconds", flush=True)


def incumbent(split, valid):
    p = WORK / "finalist9" / split
    base = np.load(p/"incumbent.npy") + np.load(p/"delta.npy")
    for name in ("fragment_likelihood", "fragment_intensity"):
        record = json.loads((RESULTS / f"{name}_validation.json").read_text())
        d, _ = normalized(WORK / name / f"{split}.npy", valid, record["floor"])
        base += record["weight"]*d
    return base


def crossfit(hits, groups):
    oof = np.empty(hits.shape[1])
    selected = []
    for fold in np.array_split(np.random.default_rng(337).permutation(np.unique(groups)), 3):
        held = np.isin(groups, fold)
        j = hits[:, ~held].mean(1).argmax()
        selected.append(GRID[j])
        oof[held] = hits[j, held]
    return oof, selected


def interval(delta, groups, macro=False):
    _, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    total = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(1051)
    boot = []
    for _ in range(2500):
        idx = rng.integers(len(n), size=len(n))
        boot.append((total[idx]/n[idx]).mean() if macro else total[idx].sum()/n[idx].sum())
    return np.quantile(boot, [.025, .975]).tolist()


def topk(scores, labels, k):
    truth = scores[labels][:, None]
    ahead = (scores > truth).sum(1)
    tie = (scores == truth).sum(1)
    return np.clip((k-ahead)/tie, 0, 1)


def spectrum_swap(base, y, valid, keys, fold_weight, floor):
    # Only replace the observation fed to the graph model. The original list,
    # incumbent scores and truth column stay attached to the same query.
    from likelihood8 import load_data
    rows, *obs = measurements("val")
    _, _, panels = panel_groups("val", rows)
    rng = np.random.default_rng(1051)
    donor = np.full(len(y), -1, int)
    for group in panels.values():
        if len(group)<2:
            continue
        indices = np.concatenate(list(group.values()))
        for i in indices:
            opt = indices[(obs[0][indices]==obs[0][i]) & (keys[indices]!=keys[i])]
            if len(opt):
                other = rng.choice(np.unique(keys[opt]))
                donor[i] = rng.choice(opt[keys[opt]==other])
    selected = donor>=0
    raw = np.load(OUT/"val.npy")
    lib, params = Library("val"), parameters()
    _, entries, _, _, _, _ = load_data("val")
    for ix, ids in entries:
        ix = np.asarray(ix)
        ix = ix[selected[ix]]
        if len(ix):
            v = score_pairs(np.repeat(donor[ix],len(ids)), np.tile(lib.index(ids),len(ix)),
                            *lib.arrays,*obs,*params)
            raw[ix,:len(ids)] = v.mean(1).reshape(len(ix),len(ids))
    path = OUT/"val_swapped.npy"
    np.save(path, raw)
    swapped,_ = normalized(path,valid,floor)
    matched,_ = normalized(OUT/"val.npy",valid,floor)
    hit = [tied(base+fold_weight[:,None]*a,y)[selected] for a in (matched,swapped)]
    return dict(n=int(selected.sum()), molecules=len(np.unique(keys[selected])),
                baseline=tied(base,y)[selected].mean(), matched=hit[0].mean(), swapped=hit[1].mean(),
                matched_minus_swapped_95=interval(hit[0]-hit[1],keys[selected]))


def validation():
    _, y, valid, keys = load("val")
    base = incumbent("val", valid)
    d, floor = normalized(OUT / "val.npy", valid, None)
    hits = np.stack([tied(base+w*d, y) for w in GRID])
    oof, selected = crossfit(hits, keys)
    gain = oof - hits[0]
    record = dict(spectra=len(y), candidates=int(valid.sum()), grid=GRID, grid_top1=hits.mean(1).tolist(),
                  grouped_top1=oof.mean(), grouped_weights=selected, baseline=hits[0].mean(),
                  net_equivalent_hits=gain.sum(), gain_95=interval(gain, keys), floor=floor,
                  individual_seed_top1={}, weight=GRID[hits.mean(1).argmax()],
                  baseline_to_graph_rescued=float(np.maximum(gain, 0).sum()),
                  baseline_to_graph_lost=float(np.maximum(-gain, 0).sum()))
    for s in SEEDS:
        a, _ = normalized(OUT / f"val_{s}.npy", valid, floor)
        record["individual_seed_top1"][s] = tied(base+record["weight"]*a, y).mean()
    fold_weight = np.empty(len(y), np.float32)
    for fold, weight in zip(np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3), selected):
        fold_weight[np.isin(keys, fold)] = weight
    combined = base + fold_weight[:, None]*d
    np.testing.assert_allclose(oof, tied(combined, y))
    record["topk"] = {k:[topk(base,y,k).mean(), topk(combined,y,k).mean()] for k in (1,5,20)}
    record["shortlist_recall"] = {k:topk(combined,y,k).mean() for k in (16,32,64,96,128)}
    rows, _, _, _, _, weights = measurements("val")
    peak_count = (weights>0).sum(1)
    meta = metadata("val")
    assert len(meta)==len(rows)==len(y)
    masks = {"0_to_2_peaks":peak_count<=2, "3_to_10_peaks":(peak_count>=3)&(peak_count<=10),
             "over_10_peaks":peak_count>10}
    instruments = np.array([r["instrument_type"] for r in meta])
    masks.update({name:instruments==name for name in np.unique(instruments)})
    record["strata"] = {name:dict(n=int(mask.sum()), baseline=hits[0,mask].mean(), combined=oof[mask].mean())
                        for name, mask in masks.items() if mask.any()}
    record["score_profile"] = json.loads((OUT / "val_profile.json").read_text())
    record["matched_spectrum_swap"] = spectrum_swap(base,y,valid,keys,fold_weight,floor)
    record["graph_alone_top1"] = tied(np.load(OUT / "val.npy"), y).mean()
    record["sha256"] = {s:digest(ROOT / f"references/graph_cut_{s}.pt") for s in SEEDS}
    panel = json.loads((RESULTS / "graph_cut_panel.json").read_text())
    record["adopt"] = bool(gain.mean() >= .03 and record["gain_95"][0] > 0 and panel["macro_gain"] > 0)
    (RESULTS / "graph_cut_validation.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


def paper():
    rec = json.loads((RESULTS / "graph_cut_validation.json").read_text())
    if not rec["adopt"]:
        raise RuntimeError("Moonshot development gate failed.")
    assert all(digest(ROOT / f"references/graph_cut_{s}.pt")==rec["sha256"][str(s)] for s in SEEDS)
    score("paper")
    _, y, valid, _ = load("paper")
    base = incumbent("paper", valid)
    assert official(base, y, valid).sum(0).tolist() == [11288, 14656, 15721]
    a, _ = normalized(OUT / "paper.npy", valid, rec["floor"])
    hits = official(base+rec["weight"]*a, y, valid)
    (RESULTS / "graph_cut_exact.json").write_text(json.dumps(dict(counts=hits.sum(0).tolist(),
                                                                 metrics=hits.mean(0).tolist()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "score-val", "validation", "paper"])
    torch.set_num_threads(2)
    action = parser.parse_args().stage
    {"fit":fit, "score-val":lambda:score("val"), "validation":validation, "paper":paper}[action]()
