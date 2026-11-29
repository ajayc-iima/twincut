"""Training panels: each training molecule against same-formula rivals.

For every molecular formula in the training fold, the measured molecules of that formula form a panel: each is the
target once, with the other measured isomers as negatives. Two further negatives per candidate set are drawn from the
benchmark's own formula-matched candidate list (numpy default_rng(1051)), so molecules without measured isomers
still have rivals. Only spectra whose structure-derived InChIKey block matches the metadata are used.
"""
from collections import defaultdict

import numpy as np

RIVALS_PER_LIST = 2
RIVAL_SEED = 1051


def formula_rivals(root):
    """{candidate-set id: two molecule ids} for every candidate set used by a training spectrum."""
    folds = np.load(root / "folds.npy")
    queries = np.unique(np.load(root / "query_ids.npy")[folds == 0])
    pool = np.load(root / "candidate_indices.npy", mmap_mode="r")
    off = np.load(root / "candidate_offsets.npy")
    positive = np.load(root / "candidate_positive.npy", mmap_mode="r")
    rng = np.random.default_rng(RIVAL_SEED)
    selected = np.full((len(queries), RIVALS_PER_LIST), -1, np.int64)
    for j, q in enumerate(queries):
        sl = slice(off[q], off[q + 1])
        negatives = pool[sl][~positive[sl].astype(bool)]
        k = min(RIVALS_PER_LIST, len(negatives))
        selected[j, :k] = rng.choice(negatives, k, replace=False)
    return queries, selected


def training_molecules(root):
    """Molecule ids the training library must contain: every training target and every drawn rival."""
    queries, selected = formula_rivals(root)
    target = np.load(root / "query_molecule_indices.npy")
    return np.unique(np.r_[target[queries], selected[selected >= 0]])


def training_panels(split, lib):
    """List of (spectrum indices within the split, target library index, negative library indices)."""
    queries, selected = formula_rivals(split.root)
    rivals = dict(zip(queries.tolist(), selected))
    target = np.load(split.root / "query_molecule_indices.npy")
    keys = np.load(split.root / "inchikeys.npy", mmap_mode="r")
    mol = target[split.query_ids]
    key = keys[mol]
    by_formula = defaultdict(dict)
    for i, r in enumerate(split.metadata):
        if key[i].decode() == r["inchikey"][:14]:
            by_formula[r["formula"]].setdefault(key[i], []).append(i)
    out = []
    for group in by_formula.values():
        panel = [mol[ix[0]] for ix in group.values()]
        for ix, t in zip(group.values(), panel):
            neg = set(panel) - {t}
            neg.update(int(m) for m in rivals[int(split.query_ids[ix[0]])] if m >= 0)
            neg.discard(t)
            neg = np.array(sorted(neg), dtype=int)
            out.append((np.asarray(ix), lib.index([t])[0], lib.index(neg)))
    return out


def panel_pairs(panels):
    """Flatten panels into (spectrum, molecule) training pairs plus panel offset tables."""
    spec, mol, pspec, pcand = [], [], [], []
    for ix, t, neg in panels:
        cand = np.r_[t, neg].astype(np.int64)
        pspec.append(np.asarray(ix, np.int64))
        pcand.append(cand)
        spec.append(np.repeat(ix, len(cand)))
        mol.append(np.tile(cand, len(ix)))
    return (np.concatenate(spec).astype(np.int64), np.concatenate(mol).astype(np.int64),
            dict(panel_spec_off=np.r_[0, np.cumsum([len(x) for x in pspec])], panel_spec=np.concatenate(pspec),
                 panel_cand_off=np.r_[0, np.cumsum([len(x) for x in pcand])], panel_cand=np.concatenate(pcand)))
