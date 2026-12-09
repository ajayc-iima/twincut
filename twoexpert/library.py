"""Fragment hypotheses of candidate structures.

Single-bond hypotheses (RDKit): every acyclic single bond is cut; either side may keep the charge. Each retained
side gives up to six masses: hydrogen shift -1/0/+1, with or without a secondary water loss when the side carries an
OH. The 30 hypothesis kinds encode whether the atoms at the cut are carbon, whether the retained side has nitrogen,
the water loss and the hydrogen shift. Each hypothesis keeps the two atoms at the cut so a graph network can give
it its own rate.

Two-bond hypotheses (numba, from the same molecular graphs): connected products that need two cuts, either the
piece between two acyclic single bonds ("middle") or one side of a ring opened at two bonds ("ring"), with hydrogen
shifts -2/0/+2. Kind = route x 15 + mass band x 3 + shift (30 kinds), mass band = int(5 x product / parent).

On-disk layout of a bond library directory:
  index.npz  ids (molecule ids, sorted), hyp_offsets, atom_offsets, edge_offsets (n + 1 each)
  mass.bin <f4, kind.bin u1, ret.bin <u2, lost.bin <u2   per hypothesis, mass-sorted within each molecule
  atom.bin u1 [atoms, 8], edge.bin <u2 [edges, 2], bond.bin u1 [edges, 3]   (directed edges, both directions)
A two-bond library directory: index.npz (ids, offsets aligned with the bond library), mass.bin, kind.bin,
atoms.bin <u2 [tokens, 4] = (retained 1, lost 1, retained 2, lost 2).
"""
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

KINDS = 30
ELEMENTS = {6: 1, 7: 2, 8: 3, 16: 4, 15: 5, 9: 6, 17: 7, 35: 8, 53: 9, 1: 10, 14: 11}
WATER = 18.010565
H_MASS = 1.007825032
# element code -> monoisotopic mass (RDKit 2026.09)
CODE_MASS = np.zeros(13)
CODE_MASS[1:12] = (12.0, 14.003074, 15.99491462, 31.972071, 30.97376163, 18.99840322, 34.96885268, 78.9183371,
                   126.904473, 1.007825032, 27.97692653)


# ----------------------------------------------------------------------------- single-bond hypotheses (RDKit)

def molecular_graph(mol):
    from rdkit import Chem
    bonds_code = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2,
                  Chem.BondType.AROMATIC: 3}
    atoms = np.zeros((mol.GetNumAtoms(), 8), np.uint8)
    for a in mol.GetAtoms():
        atoms[a.GetIdx()] = (ELEMENTS.get(a.GetAtomicNum(), 12), int(a.GetIsAromatic()), int(a.IsInRing()),
                             min(a.GetDegree(), 6), min(a.GetTotalNumHs(), 4), a.GetFormalCharge() + 2,
                             int(getattr(a.GetHybridization(), "value", a.GetHybridization())) % 8, min(a.GetNumRadicalElectrons(), 2))
    edges, bonds = [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = (bonds_code.get(b.GetBondType(), 0), int(b.IsInRing()), int(b.GetIsConjugated()))
        edges += [(u, v), (v, u)]
        bonds += [f, f]
    return atoms, np.asarray(edges, np.uint16).reshape(-1, 2), np.asarray(bonds, np.uint8).reshape(-1, 3)


def single_bond_hypotheses(smiles):
    """Sorted unique (mass, kind, retained atom, lost atom) tuples and the molecular graph."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.warning")
    periodic = Chem.GetPeriodicTable()
    h = periodic.GetMostCommonIsotopeMass(1)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid candidate SMILES {smiles}")
    n = mol.GetNumAtoms()
    edges = [[] for _ in range(n)]
    z, mass, nitrogens, hydroxyls = [], [], [], []
    for a in mol.GetAtoms():
        element, isotope = a.GetAtomicNum(), a.GetIsotope()
        mass.append((periodic.GetMassForIsotope(element, isotope) if isotope else
                     periodic.GetMostCommonIsotopeMass(element)) + h * a.GetTotalNumHs())
        z.append(element)
        nitrogens.append(int(element == 7))
        hydroxyls.append(int(element == 8 and a.GetTotalNumHs() > 0))
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        cut = not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
        edges[u].append((v, cut))
        edges[v].append((u, cut))
    # breadth-first tree from atom 0; subtree sums give the mass on each side of every cut bond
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
    graph = molecular_graph(mol)
    if len(order) != n:
        return [], graph  # disconnected structures (salts) explain nothing; every peak is background
    for v in reversed(order[1:]):
        u = parent[v]
        mass[u] += mass[v]
        nitrogens[u] += nitrogens[v]
        hydroxyls[u] += hydroxyls[v]
    events = []
    for u, v in cuts:
        for retained, lost, m, nitrogen, oh in (
            (v, u, mass[v], nitrogens[v], hydroxyls[v]),
            (u, v, mass[0] - mass[v], nitrogens[0] - nitrogens[v], hydroxyls[0] - hydroxyls[v]),
        ):
            kind = 4 * int(z[retained] != 6) + 2 * int(z[lost] != 6) + int(nitrogen > 0)
            for loss, category in ((0., kind), (WATER, 8 + int(nitrogen > 0))):
                if loss and not oh:
                    continue
                for shift in (-1, 0, 1):
                    value = m - loss + shift * h
                    if 5 < value < mass[0] - 1:
                        events.append((round(value, 4), 3 * category + shift + 1, retained, lost))
    return sorted(set(events)), graph


def _block(lines):
    out = []
    for smiles in lines:
        events, (atoms, edges, bonds) = single_bond_hypotheses(smiles)
        if events:
            m, k, r, l = map(np.asarray, zip(*events))
        else:
            m = k = r = l = np.zeros(0)
        out.append((m.astype("<f4").tobytes(), k.astype("u1").tobytes(), r.astype("<u2").tobytes(),
                    l.astype("<u2").tobytes(), atoms.tobytes(), edges.astype("<u2").tobytes(), bonds.tobytes(),
                    len(m), len(atoms), len(edges)))
    return out


def build_bond_library(ids, smiles, dest, workers=4):
    """ids: sorted molecule ids; smiles: the SMILES of each id, same order."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = ("mass", "kind", "ret", "lost", "atom", "edge", "bond")
    files = {k: (dest / f"{k}.partial").open("wb") for k in names}
    sizes = []
    chunks = (smiles[i:i + 320] for i in range(0, len(smiles), 320))
    with ProcessPoolExecutor(workers) as pool:
        while group := list(itertools.islice(chunks, workers * 4)):
            for result in pool.map(_block, group):
                for item in result:
                    for k, b in zip(names, item[:7]):
                        files[k].write(b)
                    sizes.append(item[7:])
    for f in files.values():
        f.close()
    s = np.asarray(sizes, np.int64).reshape(-1, 3)
    offsets = {k: np.r_[0, np.cumsum(s[:, i])] for i, k in enumerate(("hyp_offsets", "atom_offsets", "edge_offsets"))}
    for k in names:
        (dest / f"{k}.partial").replace(dest / f"{k}.bin")
    np.savez(dest / "index.npz", ids=np.asarray(ids), **offsets)


class BondLibrary:
    def __init__(self, path):
        p = Path(path)
        with np.load(p / "index.npz") as f:
            self.ids, self.hyp, self.atom_off, self.edge_off = f["ids"], f["hyp_offsets"], f["atom_offsets"], f["edge_offsets"]
        self.mass = np.memmap(p / "mass.bin", "<f4", "r")
        self.kind = np.memmap(p / "kind.bin", "u1", "r")
        self.ret = np.memmap(p / "ret.bin", "<u2", "r")
        self.lost = np.memmap(p / "lost.bin", "<u2", "r")
        self.atom = np.memmap(p / "atom.bin", "u1", "r").reshape(-1, 8)
        self.edge = np.memmap(p / "edge.bin", "<u2", "r").reshape(-1, 2)
        self.bond = np.memmap(p / "bond.bin", "u1", "r").reshape(-1, 3)

    def index(self, molecules):
        ix = self.ids.searchsorted(molecules)
        np.testing.assert_array_equal(self.ids[ix], molecules)
        return ix

    def merged(self, i):
        """Unique (mass, kind) hypotheses of molecule i (used by the kind-level rate table)."""
        a, b = self.hyp[i], self.hyp[i + 1]
        pairs = sorted(set(zip(np.asarray(self.mass[a:b]).tolist(), np.asarray(self.kind[a:b]).tolist())))
        return (np.array([p[0] for p in pairs], np.float32), np.array([p[1] for p in pairs], np.uint8))


# ----------------------------------------------------------------------------- two-bond hypotheses (numba)

def _numba_tokens():
    from numba import njit

    @njit(cache=True)
    def find(parent, a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    @njit(cache=True)
    def components(n, bu, bv, skip1, skip2, parent):
        for a in range(n):
            parent[a] = a
        for e in range(len(bu)):
            if e == skip1 or e == skip2:
                continue
            x, y = find(parent, bu[e]), find(parent, bv[e])
            if x != y:
                parent[x] = y
        for a in range(n):
            parent[a] = find(parent, a)

    @njit(cache=True)
    def enumerate_molecule(elem, nh, bu, bv, single, inring, hm, code_mass, out_m, out_k, out_a):
        n = len(elem)
        am = np.empty(n)
        for a in range(n):
            if elem[a] < 1 or elem[a] > 11:
                return 0
            am[a] = code_mass[elem[a]] + nh[a] * hm
        total = am.sum()
        nb = len(bu)
        parent = np.empty(n, np.int64)
        bridge = np.zeros(nb, np.bool_)
        for e in range(nb):
            components(n, bu, bv, e, -1, parent)
            bridge[e] = parent[bu[e]] != parent[bv[e]]
        k = 0
        for e1 in range(nb):
            for e2 in range(e1 + 1, nb):
                mid = bridge[e1] and bridge[e2] and single[e1] and single[e2] and not inring[e1] and not inring[e2]
                ring = (not bridge[e1]) and (not bridge[e2]) and inring[e1] and inring[e2]
                if not (mid or ring):
                    continue
                components(n, bu, bv, e1, e2, parent)
                if ring and parent[bu[e1]] == parent[bv[e1]]:
                    continue  # the two ring bonds are not in one cycle
                ends = (bu[e1], bv[e1], bu[e2], bv[e2])
                for side in range(4):
                    root = parent[ends[side]]
                    touch1 = parent[bu[e1]] == root or parent[bv[e1]] == root
                    touch2 = parent[bu[e2]] == root or parent[bv[e2]] == root
                    if not (touch1 and touch2):
                        continue
                    if mid and (parent[bu[e1]] == root and parent[bv[e1]] == root):
                        continue
                    first = -1
                    for s2 in range(4):
                        if parent[ends[s2]] == root:
                            first = s2
                            break
                    if first != side:
                        continue
                    m = 0.
                    for a in range(n):
                        if parent[a] == root:
                            m += am[a]
                    r1 = bu[e1] if parent[bu[e1]] == root else bv[e1]
                    l1 = bv[e1] if r1 == bu[e1] else bu[e1]
                    r2 = bu[e2] if parent[bu[e2]] == root else bv[e2]
                    l2 = bv[e2] if r2 == bu[e2] else bu[e2]
                    if mid and (parent[l1] == root or parent[l2] == root):
                        continue
                    band = min(4, max(0, int(5 * m / total)))
                    route = 0 if mid else 1
                    for sh in range(3):
                        v = m + (sh - 1) * 2 * hm
                        if v <= 5 or v >= total - 1:
                            continue
                        if k >= len(out_m):
                            return -1
                        out_m[k] = v
                        out_k[k] = route * 15 + band * 3 + sh
                        out_a[k, 0], out_a[k, 1], out_a[k, 2], out_a[k, 3] = r1, l1, r2, l2
                        k += 1
        return k

    return enumerate_molecule


def two_bond_tokens(lib, i, cap=200000, _fn=[]):
    if not _fn:
        _fn.append(_numba_tokens())
    a0, a1 = lib.atom_off[i], lib.atom_off[i + 1]
    e0, e1 = lib.edge_off[i], lib.edge_off[i + 1]
    atom = np.asarray(lib.atom[a0:a1])
    edge = np.asarray(lib.edge[e0:e1]).astype(np.int64)
    bond = np.asarray(lib.bond[e0:e1])
    keep = edge[:, 0] < edge[:, 1]
    om, ok, oa = np.empty(cap), np.empty(cap, np.uint8), np.empty((cap, 4), np.int64)
    k = _fn[0](atom[:, 0].astype(np.int64), atom[:, 4].astype(np.float64), edge[keep, 0], edge[keep, 1],
               bond[keep, 0] == 0, bond[keep, 1] == 1, H_MASS, CODE_MASS, om, ok, oa)
    if k < 0:
        return two_bond_tokens(lib, i, cap * 4)
    o = np.argsort(om[:k], kind="stable")
    return om[:k][o], ok[:k][o], oa[:k][o]


def build_pair_library(lib, dest, molecules=None):
    """Two-bond tokens for all molecules of a bond library, or only for the molecule ids in `molecules`
    (offsets stay aligned with the whole bond library; other molecules get no tokens)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    idx = np.arange(len(lib.ids)) if molecules is None else np.unique(lib.index(np.asarray(molecules)))
    files = {x: open(dest / f"{x}.partial", "wb") for x in ("mass", "kind", "atoms")}
    counts = np.zeros(len(lib.ids), np.int64)
    for i in idx:
        m, k, a = two_bond_tokens(lib, int(i))
        files["mass"].write(m.astype("<f4").tobytes())
        files["kind"].write(k.astype("u1").tobytes())
        files["atoms"].write(a.astype("<u2").tobytes())
        counts[i] = len(m)
    for x, f in files.items():
        f.close()
        (dest / f"{x}.partial").replace(dest / f"{x}.bin")
    np.savez(dest / "index.npz", ids=lib.ids, offsets=np.r_[0, np.cumsum(counts)])


class PairLibrary:
    def __init__(self, path):
        p = Path(path)
        with np.load(p / "index.npz") as f:
            self.ids, self.off = f["ids"], f["offsets"]
        self.mass = np.memmap(p / "mass.bin", "<f4", "r")
        self.kind = np.memmap(p / "kind.bin", "u1", "r")
        self.atoms = np.memmap(p / "atoms.bin", "<u2", "r").reshape(-1, 4)


def read_smiles(path, ids):
    """SMILES of the given sorted molecule ids from a JSON-lines file (line index = molecule id)."""
    out, j = [], 0
    with open(path, encoding="utf8") as f:
        for i, line in enumerate(f):
            if j < len(ids) and i == ids[j]:
                out.append(json.loads(line))
                j += 1
    assert j == len(ids)
    return out
