"""Structure-based strata requested by the 9 December 2026 referee report (needs RDKit; run in the x64 venv).

  python scripts/revision_chem.py            -> adds "structure_strata" and "fresh_gnps_similarity_strata" to
                                                results/revision_checks.json

structure_strata: on validation (out of fold) and the three external cohorts, Hit@1, shortlist recall, accuracy given
a shortlisted target, and the two-cut minus single-cut stage-2 contrast, by ring count, aromatic ring count and
nearest-neighbour Tanimoto similarity of the target to the MassSpecGym training molecules (Morgan radius 2, 4,096
bits, as in review3_checks.py).
fresh_gnps_similarity_strata: the registered H1 contrast (TwinCut minus the 40-weight ensemble, molecule weighted) on
fresh GNPS, split by the target's maximum Tanimoto similarity to the training molecules and the two earlier external
target pools. Descriptive; a further look at the confirmatory cohort.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoexpert import metrics, paths  # noqa: E402
from evaluate import bundle  # noqa: E402
import revision_checks as rc  # noqa: E402

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, rdMolDescriptors  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def describe(smi):
    mol = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)
    return fp, rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol)


def external_targets(name, identifiers):
    mols = {}
    with gzip.open(paths.REFERENCE / "candidates" / f"{name}.molecules.tsv.gz", "rt", encoding="utf8") as raw:
        for row in csv.DictReader(raw, delimiter="\t"):
            mols[int(row["mol"])] = row["smiles"]
    target = {}
    with gzip.open(paths.REFERENCE / "candidates" / f"{name}.lists.tsv.gz", "rt", encoding="utf8") as raw:
        for row in csv.DictReader(raw, delimiter="\t"):
            target[row["identifier"]] = mols[int(row["molecules"].split()[int(row["target_position"])])]
    return [target[str(i)] for i in identifiers]


def val_targets():
    rows = [r for r in csv.DictReader(open(paths.data() / "massspecgym/metadata.tsv", encoding="utf8"),
                                      delimiter="\t") if r["fold"] == "val"]
    return [r["smiles"] for r in rows]


def train_pool():
    folds = np.load(paths.data() / "massspecgym/folds.npy", mmap_mode="r")
    qmol = np.load(paths.data() / "massspecgym/query_molecule_indices.npy", mmap_mode="r")
    qids = np.load(paths.data() / "massspecgym/query_ids.npy", mmap_mode="r")
    train_mols = np.unique(qmol[qids[folds == 0]])
    with open(paths.data() / "massspecgym/molecules.jsonl", encoding="utf8") as handle:
        smiles = [json.loads(line) for line in handle if line.strip()]
    pool = {}
    for i in train_mols:
        mol = Chem.MolFromSmiles(smiles[int(i)])
        pool.setdefault(Chem.MolToInchiKey(mol).split("-")[0], AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096))
    return list(pool.values())


def nearest(smiles_list, pool):
    cache, out = {}, []
    for s in smiles_list:
        if s not in cache:
            fp, _, _ = describe(s)
            cache[s] = max(DataStructs.BulkTanimotoSimilarity(fp, pool))
        out.append(cache[s])
    return np.array(out)


def hits(name):
    """Two-cut cascade, single-cut cascade and ensemble hits on all scored queries (primary mask returned)."""
    d = rc.load(name) if name != "val" else bundle("val")
    y = d["labels"]
    ref = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    if name == "val":
        with np.load(paths.data() / "scores/val_oof.npz") as oof:
            top = oof["shortlist"]
            two = rc.hits_from(oof["final"], y, top)
            single = rc.hits_from(oof["single"], y, top)
        p = np.ones(len(y), bool)
    else:
        w_single = json.loads((paths.RESULTS / "revision_checks.json").read_text())[
            "single_cut_stage2"]["stage2_weights"]["single_cut_three_seed_mean"]
        _, top, _, final = rc.run_cascade(d)
        _, _, _, final_single = rc.run_cascade(d, w_single, d["forward1"])
        two, single = metrics.hit1(final, y), metrics.hit1(final_single, y)
        p = d["primary"]
    return d, p, dict(two=two, single=single, stack40=ref[f"{name}_stack40"].astype(np.float64),
                      inside=(top & y).any(1).astype(float))


def block(h, keys, m):
    out = dict(spectra=int(m.sum()), molecules=int(len(np.unique(keys[m]))),
               hit1=float(h["two"][m].mean()), shortlist_recall=float(h["inside"][m].mean()),
               hit1_given_shortlisted=float(h["two"][m & (h["inside"] > 0)].mean()) if (m & (h["inside"] > 0)).any()
               else None)
    if out["molecules"] >= 20:
        out["two_minus_single"] = metrics.contrast(h["two"][m], h["single"][m], keys[m])
        out["twincut_minus_ensemble"] = metrics.contrast(h["two"][m], h["stack40"][m], keys[m])
    return out


def main():
    import torch
    torch.set_num_threads(4)
    target_path = paths.RESULTS / "revision_checks.json"
    out = json.loads(target_path.read_text())
    pool = train_pool()
    strata = {}
    tg_smiles = {}
    for name in ("val",) + rc.EXTERNAL:
        d, p, h = hits(name)
        smiles = val_targets() if name == "val" else external_targets(name, d["identifiers"])
        tg_smiles[name] = (smiles, p)
        desc = {s: describe(s)[1:] for s in set(smiles)}
        rings = np.array([desc[s][0] for s in smiles])
        arom = np.array([desc[s][1] for s in smiles])
        sim = nearest(smiles, pool)
        keys = d["keys"]
        groups = {"rings 0-1": rings <= 1, "rings 2": rings == 2, "rings 3": rings == 3, "rings >=4": rings >= 4,
                  "aromatic rings 0": arom == 0, "aromatic rings 1": arom == 1, "aromatic rings >=2": arom >= 2,
                  "Tanimoto to training <0.5": sim < .5, "Tanimoto to training 0.5-0.8": (sim >= .5) & (sim < .8),
                  "Tanimoto to training >=0.8": sim >= .8}
        strata[name] = {g: block(h, keys, m & p) for g, m in groups.items() if (m & p).sum() >= 20}
        strata[name]["all"] = block(h, keys, p)
        strata[name]["median_rings"] = float(np.median(rings[p]))
        strata[name]["share_no_aromatic_ring"] = float((arom[p] == 0).mean())
    out["structure_strata"] = strata
    # Fresh GNPS: H1 contrast by similarity to training molecules plus the earlier external targets.
    earlier = {}
    for name in ("massbank", "gnps"):
        smiles, p = tg_smiles[name]
        for s, keep in zip(smiles, p):
            if keep or name == "massbank":
                mol = Chem.MolFromSmiles(s)
                earlier.setdefault(Chem.MolToInchiKey(mol).split("-")[0],
                                   AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096))
    d, p, h = hits("gnps_fresh")
    smiles = tg_smiles["gnps_fresh"][0]
    sim = np.maximum(nearest(smiles, pool), nearest(smiles, list(earlier.values())))
    keys = d["keys"]
    fresh = {}
    for label, m in (("<0.5", sim < .5), ("0.5-0.8", (sim >= .5) & (sim < .8)), ("0.8-<1", (sim >= .8) & (sim < 1)),
                     ("=1.0", sim >= 1)):
        m = m & p
        fresh[label] = dict(spectra=int(m.sum()), molecules=int(len(np.unique(keys[m]))),
                            twincut=metrics.macro(h["two"][m], keys[m]), ensemble=metrics.macro(h["stack40"][m], keys[m]),
                            contrast=metrics.contrast(h["two"][m], h["stack40"][m], keys[m]))
    fresh["note"] = ("maximum Tanimoto of each fresh GNPS target to MassSpecGym training molecules and to the MassBank "
                     "and first GNPS targets; molecule-weighted values; 2,500 molecule-bootstrap resamples")
    out["fresh_gnps_similarity_strata"] = fresh
    target_path.write_text(json.dumps(out, indent=1))
    print(json.dumps(fresh, indent=1))


if __name__ == "__main__":
    main()
