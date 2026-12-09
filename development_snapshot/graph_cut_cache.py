"""Build mass-sorted, directed cleavage hypotheses from candidate structures with RDKit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
OUT = WORK / "graph_cut10"
PERIODIC = Chem.GetPeriodicTable()
H = PERIODIC.GetMostCommonIsotopeMass(1)
RDLogger.DisableLog("rdApp.warning")


def fragments(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid candidate SMILES {smiles}")
    n = mol.GetNumAtoms()
    edges = [[] for _ in range(n)]
    z, mass, nitrogens, hydroxyls = [], [], [], []
    for a in mol.GetAtoms():
        element = a.GetAtomicNum()
        isotope = a.GetIsotope()
        mass.append((PERIODIC.GetMassForIsotope(element, isotope) if isotope else
                     PERIODIC.GetMostCommonIsotopeMass(element)) + H * a.GetTotalNumHs())
        z.append(element)
        nitrogens.append(int(element == 7))
        hydroxyls.append(int(element == 8 and a.GetTotalNumHs() > 0))
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        cut = not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
        edges[u].append((v, cut))
        edges[v].append((u, cut))
    parent = [-2] * n
    parent[0] = -1
    order, cuts = [0], []
    for u in order:
        for v, cut in edges[u]:
            if parent[v] == -2:
                parent[v] = u
                order.append(v)
                if cut:
                    cuts.append((u, v))
    if len(order) != n:
        return []  # Background-only spectrum for disconnected salts.
    for v in reversed(order[1:]):
        u = parent[v]
        mass[u] += mass[v]
        nitrogens[u] += nitrogens[v]
        hydroxyls[u] += hydroxyls[v]
    events = set()
    for u, v in cuts:
        for retained, lost, m, nitrogen, oh in (
            (v, u, mass[v], nitrogens[v], hydroxyls[v]),
            (u, v, mass[0]-mass[v], nitrogens[0]-nitrogens[v], hydroxyls[0]-hydroxyls[v]),
        ):
            kind = 4 * int(z[retained] != 6) + 2 * int(z[lost] != 6) + int(nitrogen > 0)
            # The secondary water loss is a latent hypothesis conditional on a retained OH.
            for loss, category in ((0., kind), (18.010565, 8 + int(nitrogen > 0))):
                if loss and not oh:
                    continue
                for shift in (-1, 0, 1):
                    value = m - loss + shift * H
                    if 5 < value < mass[0] - 1:
                        events.add((round(value, 4), 3 * category + shift + 1))
    return sorted(events)


def candidate_ids(split):
    def arr(key):
        return np.load(CACHE / (key + ".npy"), mmap_mode="r")
    if split == "paper":
        folder = WORK / "paper_table3"
        pool = np.load(folder / "pool.npy", mmap_mode="r")
        counts = np.load(folder / "counts.npy")
        return folder, np.unique(pool[np.arange(pool.shape[1]) < counts[:, None]])
    queries = np.unique(arr("query_ids")[arr("folds") == (0 if split == "train" else 1)])
    target, pool, off = arr("query_molecule_indices"), arr("candidate_indices"), arr("candidate_offsets")
    if split == "panel":
        return CACHE, np.unique(target[queries])
    if split == "train":
        # Two reproducible real formula-list rivals in addition to measured train isomers.
        rng = np.random.default_rng(1051)
        positive = arr("candidate_positive")
        selected = np.full((len(queries), 2), -1, np.int32)
        for j, q in enumerate(queries):
            sl = slice(off[q], off[q+1])
            negatives = pool[sl][~positive[sl].astype(bool)]
            k = min(2, len(negatives))
            selected[j, :k] = rng.choice(negatives, k, replace=False)
        np.savez(OUT / "rivals.npz", queries=queries, selected=selected)
        return CACHE, np.unique(np.r_[target[queries], selected[selected >= 0]])
    return CACHE, np.unique(np.concatenate([pool[off[q]:off[q+1]] for q in queries]))


def fragment_block(lines):
    mass, kind, counts = [], [], []
    for line in lines:
        events = fragments(json.loads(line))
        if events:
            m, k = zip(*events)
            mass.append(np.asarray(m, "<f4").tobytes())
            kind.append(bytes(k))
        counts.append(len(events))
    return b"".join(mass), b"".join(kind), counts


def write_library(split, path, ids, dest, block, workers):
    dest.mkdir(parents=True, exist_ok=True)
    def batches():
        j = 0
        batch = []
        with path.open(encoding="utf8") as f:
            for i, line in enumerate(f):
                if i == ids[j]:
                    j += 1
                    batch.append(line)
                    if len(batch)==320:
                        yield batch
                        batch = []
                    if j==len(ids):
                        break
        assert j==len(ids)
        if batch:
            yield batch
    sizes = []
    chunks = batches()
    with ProcessPoolExecutor(workers) as pool, (dest/"mass.partial").open("wb") as mf, (
        dest/"kind.partial").open("wb") as kf:
        while group := list(itertools.islice(chunks,workers*4)):
            previous = len(sizes)
            for mass, kind, n in pool.map(block,group):
                mf.write(mass)
                kf.write(kind)
                sizes.extend(n)
            if len(sizes)//50000>previous//50000:
                print(split,len(sizes),"/",len(ids),flush=True)
    assert len(ids)==len(sizes)
    offsets = np.r_[0,np.cumsum(sizes,dtype=np.int64)]
    (dest/"mass.partial").replace(dest/"mass.bin")
    (dest/"kind.partial").replace(dest/"kind.bin")
    np.savez(dest/"index.partial.npz",ids=ids,offsets=offsets)
    (dest/"index.partial.npz").replace(dest/"index.npz")
    print(split,len(ids),"graphs",offsets[-1],"events",flush=True)


def build(split,workers):
    folder, ids = candidate_ids(split)
    write_library(split,folder/"molecule_smiles.jsonl",ids,OUT/split,fragment_block,workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=["train", "panel", "val", "paper"])
    p.add_argument("--workers",type=int,default=3)
    OUT.mkdir(exist_ok=True)
    args = p.parse_args()
    for split in args.splits:
        build(split,args.workers)
