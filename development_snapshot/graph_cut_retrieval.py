"""Transfer measured product ions only when an analogue shares a rooted cleavage fragment."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]/"work"
OUT = WORK/"graph_cut10"
NEIGHBORS = 8


def neighbors():
    from scipy.sparse import csr_matrix, vstack
    from graph_cut_likelihood import cache, measurements, panel_groups
    train_rows, train_c, *_ = measurements("train")
    val_rows, _, *_ = measurements("val")
    tr, _, train = panel_groups("train", train_rows)
    va, _, val = panel_groups("val", val_rows)
    # The candidate and reference columns are identities, including SMILES duplicates.
    train_rows_by_key = defaultdict(list)
    for group in train.values():
        for key, ix in group.items():
            train_rows_by_key[key].extend(ix)
    reference = np.array([tr[ix[0]] for ix in train_rows_by_key.values()])
    panel = np.unique([va[ix[0]] for group in val.values() if len(group)>1 for ix in group.values()])
    keys = cache("inchikeys")
    assert not np.intersect1d(keys[panel], keys[reference]).size
    fp = cache("fingerprints_packed")
    x = vstack([csr_matrix(np.unpackbits(fp[a], axis=1), dtype="f")
                for a in np.array_split(reference, 48)]).tocsr()
    y = csr_matrix(np.unpackbits(fp[panel], axis=1), dtype="f")
    a = np.asarray(y.sum(1))
    b = np.asarray(x.sum(1)).T
    common = (y @ x.T).toarray()
    similarity = common/(a+b-common).clip(1)
    ix, sim = [], []
    for adduct in (0, 1):
        ok = np.array([(train_c[rows]//10==adduct).any() for rows in train_rows_by_key.values()])
        score = np.where(ok, similarity, -1.)
        top = np.argsort(-score, axis=1, kind="stable")[:, :NEIGHBORS]
        ix.append(reference[top])
        sim.append(np.take_along_axis(score, top, axis=1))
    np.savez(OUT/"analogs.npz", panel=panel, neighbors=np.stack(ix,axis=1),
             similarity=np.stack(sim,axis=1))
    print(len(panel), "candidates", len(reference), "train reference structures", flush=True)


def chemistry():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    d = np.load(OUT/"analogs.npz")
    wanted = set(np.unique(np.r_[d["panel"], d["neighbors"].ravel()]).tolist())
    with (WORK/"massspecgym_data/cache/molecule_smiles.jsonl").open(encoding="utf8") as f, (
        OUT/"rooted_fragments.jsonl").open("w", encoding="utf8") as dest:
        for i, line in enumerate(f):
            if i not in wanted:
                continue
            mol = Chem.MolFromSmiles(json.loads(line))
            cuts = set()
            for b in mol.GetBonds():
                if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:
                    continue
                cut = Chem.FragmentOnBonds(mol, [b.GetIdx()], dummyLabels=[(0,0)])
                parts = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=False)
                if len(parts)!=2:
                    continue
                keys = [Chem.MolToSmiles(p, isomericSmiles=False) for p in parts]
                masses = [round(Descriptors.ExactMolWt(p), 4) for p in parts]
                for j in (0, 1):
                    cuts.add((keys[j], keys[1-j], masses[j]))
            dest.write(json.dumps([i, sorted(cuts)])+"\n")
    print(len(wanted), "rooted cleavage libraries", flush=True)


def alignments(target, reference):
    # A conserved product transfers directly. A conserved neutral loss transfers
    # with the mass difference between the two retained products.
    aligned = set()
    for p, loss, mass in target:
        for q, other, ref_mass in reference:
            if p == q or loss == other:
                for shift in (-1.007825, 0., 1.007825):
                    aligned.add((mass+shift, ref_mass+shift))
    if not aligned:
        return np.empty((2,0))
    return np.array(sorted(aligned)).T


def panel():
    from graph_cut_likelihood import (GRID, ION, RESULTS, Library, cache, interval, measurements,
                                      panel_groups, parameters, score_pairs)
    from graph_cut_panel import hit, normalize
    with (OUT/"rooted_fragments.jsonl").open(encoding="utf8") as f:
        cuts = dict(json.loads(line) for line in f)
    with np.load(OUT/"analogs.npz") as f:
        references = {m:(ix, sim) for m, ix, sim in zip(f["panel"], f["neighbors"], f["similarity"])}
    train_rows, train_c, _, train_mz, train_sd, train_weight = measurements("train")
    tr, _, tr_group = panel_groups("train", train_rows)
    by_key = defaultdict(list)
    for group in tr_group.values():
        for key, ix in group.items():
            by_key[key].extend(ix)
    train_by_mol = {tr[ix[0]]:np.asarray(ix) for ix in by_key.values()}
    rows, *obs = measurements("val")
    c, precursor, mz, sd, weight = obs
    mol, _, panels = panel_groups("val", rows)
    fp = cache("fingerprints_packed")
    mist = np.load(WORK/"mist_v2_val_prob.npy", mmap_mode="r")
    with np.load(WORK/"views8/val/inputs.npz") as f:
        order = f["order"]
    lib, params = Library("panel"), parameters()
    records = []
    for formula, group in sorted(panels.items()):
        if len(group)<2:
            continue
        ix = np.concatenate(list(group.values()))
        ids = np.array([mol[g[0]] for g in group.values()])
        target = np.repeat(np.arange(len(ids)), [len(g) for g in group.values()])
        bits = np.unpackbits(fp[ids],axis=1).astype("f")
        bits /= np.linalg.norm(bits,axis=1,keepdims=True).clip(1e-8)
        g = score_pairs(np.repeat(ix,len(ids)), np.tile(lib.index(ids),len(ix)), *lib.arrays,
                        *obs, *params).mean(1).reshape(len(ix),len(ids))
        baseline = normalize(mist[order[ix]] @ bits.T) + 2*normalize(g)
        retrieval = np.zeros_like(g)
        for j, m in enumerate(ids):
            nn, sim = references[m]
            for choice in np.unique(c[ix]):
                a = choice//10
                bank = defaultdict(float)
                for ref, similarity in zip(nn[a], sim[a]):
                    pred, src = alignments(cuts[m], cuts[ref])
                    if not len(pred):
                        continue
                    rr = train_by_mol[ref]
                    rr = rr[train_c[rr]//10==a]
                    distance = 5*(train_c[rr]//5!=choice//5) + abs(train_c[rr]%5-choice%5)
                    rr = rr[distance==distance.min()]
                    for r in rr:
                        take = train_weight[r]>0
                        if not take.any():
                            continue
                        # A noisy donor peak activates only graph-compatible paths.
                        error = (src[:,None]-train_mz[r,take])/train_sd[r,take]
                        strength = np.max(np.exp(-.5*np.square(error))*train_weight[r,take],axis=1)
                        support = {}
                        for k in np.flatnonzero(strength>1e-5):
                            target_mass = round(pred[k],4)
                            support[target_mass] = max(support.get(target_mass,0.),strength[k])
                        for target_mass, v in support.items():
                            bank[target_mass] += v*similarity**4/len(rr)
                if bank:
                    masses, intensity = np.array(list(bank.items())).T
                    for row in np.where(c[ix]==choice)[0]:
                        r = ix[row]
                        keep = masses < precursor[r]-1.5-ION[a]
                        take = weight[r]>0
                        if not keep.any() or not take.any():
                            continue
                        diff = (mz[r,take,None]-masses[keep])/sd[r,take,None]
                        expected = np.exp(-.5*diff**2) @ intensity[keep]
                        den = expected*(precursor[r]-1.5)*.39894228/sd[r,take]
                        # Remaining background absorbs donor peaks that cannot transfer.
                        retrieval[row,j] = weight[r,take] @ np.log(.65+.35*den/intensity[keep].sum())
        h = np.stack([hit(baseline+w*normalize(retrieval),target) for w in GRID],axis=1)
        records.append((np.repeat(formula,len(ix)), ids[target], h, hit(retrieval,target)))
    formulas, molecules, h, only = map(np.concatenate,zip(*records))
    _, inv = np.unique(molecules,return_inverse=True)
    w = 1/np.bincount(inv)[inv]
    choices, oof = [], np.empty(len(h))
    for fold in np.array_split(np.random.default_rng(337).permutation(np.unique(formulas)),3):
        held = np.isin(formulas,fold)
        best = np.average(h[~held],weights=w[~held],axis=0).argmax()
        choices.append(GRID[best])
        oof[held] = h[held,best]
    gain = oof-h[:,0]
    result = dict(spectra=len(h), molecules=len(np.unique(molecules)), neighbors=NEIGHBORS,
                  baseline_macro=np.average(h[:,0],weights=w), retrieval_only_macro=np.average(only,weights=w),
                  combined_macro=np.average(oof,weights=w), macro_gain=np.average(gain,weights=w),
                  gain_95=interval(gain,molecules,macro=True), fold_weights=choices)
    (RESULTS/"graph_cut_retrieval_panel.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["neighbors","chemistry","panel"])
    {"neighbors":neighbors, "chemistry":chemistry, "panel":panel}[p.parse_args().stage]()
