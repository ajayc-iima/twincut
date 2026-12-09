"""Third-review checks: acquisition covariates and global structural similarity.

1. Instrument class and collision-energy (CE) composition of every cohort, and
   validation reweighted to each external cohort's joint (mass x length x
   instrument x CE) composition.
2. TwinCut--ensemble contrast on MassBank stratified by instrument and CE.
3. Nearest-neighbour Morgan-Tanimoto similarity of each external target to the
   MassSpecGym training molecules, and of the fresh GNPS targets to the two
   earlier external target pools.

Uses saved score bundles and query metadata only. Writes results/review3_checks.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from evaluate import bundle  # noqa: E402
from stratify import bands  # noqa: E402

MASS = [0, 200, 300, 400, 500, 1e9]
LENGTH = [0, 32, 128, 255, 256]
MODEL = json.loads((paths.MODELS / "fusion.json").read_text())
CE_EDGES = (16, 31, 51)
CE_NAMES = ("unrecorded", "<16", "16-31", "31-51", ">=51")


def cascade_hits(name, d):
    if name == "val":
        with np.load(paths.data() / "scores/val_oof.npz") as oof:
            return np.where((oof["shortlist"] & d["labels"]).any(1), metrics.hit1(oof["final"], d["labels"]), 0.)
    valid = np.isfinite(d["mist_balanced"])
    _, _, _, final = fusion.apply_frozen(MODEL, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"],
                                         valid, lambda top: d["forward2"])
    return metrics.hit1(final, d["labels"])


def ce_bin(x):
    if x in (None, "", "None"):
        return 0
    x = float(x)
    return 1 + int(sum(x >= e for e in CE_EDGES))


def covariates(name):
    if name == "val":
        rows = [r for r in csv.DictReader(open(paths.data() / "massspecgym/metadata.tsv", encoding="utf8"),
                                         delimiter="\t") if r["fold"] == "val"]
        d = bundle("val")
        if not np.allclose([float(r["precursor_mz"]) for r in rows], d["precursor"], atol=1e-3):
            raise ValueError("validation metadata rows do not align with the score bundle")
        raw_inst = [r["instrument_type"] for r in rows]
        raw_ce = [r["collision_energy"] for r in rows]
    else:
        rows = list(csv.DictReader(open(paths.REFERENCE / f"{name}_queries.tsv", encoding="utf8"), delimiter="\t"))
        raw_inst = [r["instrument"] for r in rows]
        raw_ce = [r["collision_energy"] for r in rows]
    inst = np.array([1 if s and "orbitrap" in s.lower() else 0 for s in raw_inst], int)
    ce = np.array([ce_bin(x) for x in raw_ce], int)
    return inst, ce


def share(counter, total):
    return {k: v / total for k, v in counter.items()}


def main():
    ref = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    out, cache = {}, {}
    for name in ("val", "massbank", "gnps", "gnps_fresh"):
        d = bundle(name)
        p = d.get("primary", np.ones(len(d["labels"]), bool))
        h = {"cascade": cascade_hits(name, d),
             "stack40": ref[f"{name}_stack40"].astype(np.float64),
             "mist_cosine": metrics.hit1(np.where(np.isfinite(d["mist_cosine"]), d["mist_cosine"], -np.inf), d["labels"])}
        m, l = bands(d)
        inst, ce = covariates(name)
        h = {k: v[p] for k, v in h.items()}
        m, l, inst, ce, keys = m[p], l[p], inst[p], ce[p], d["keys"][p]
        cache[name] = (h, m, l, inst, ce, keys)
        inst_counts = dict(zip(*np.unique(inst, return_counts=True)))
        ce_counts = dict(zip(*np.unique(ce, return_counts=True)))
        out[name] = dict(spectra=int(p.sum()), molecules=int(len(np.unique(keys))),
                         orbitrap=int(inst_counts.get(1, 0)), qtof=int(inst_counts.get(0, 0)),
                         ce={CE_NAMES[k]: int(v) for k, v in ce_counts.items()},
                         hit1={k: float(v.mean()) for k, v in h.items()})
    # Validation reweighted to each external joint (mass x length x instrument x CE) composition.
    hv, mv, lv, iv, cv, _ = cache["val"]
    cell_v = (((mv * 10 + lv) * 2 + iv) * 5 + cv)
    for name in ("massbank", "gnps", "gnps_fresh"):
        _, me, le, ie, ce_, _ = cache[name]
        cell_e = (((me * 10 + le) * 2 + ie) * 5 + ce_)
        w = np.zeros(len(cell_v))
        covered = 0.0
        for c in np.unique(cell_e):
            target = (cell_e == c).mean()
            src = cell_v == c
            if src.any():
                w[src] = target / src.sum()
                covered += target
        out[f"val_reweighted_to_{name}"] = dict(
            external_share_covered=float(covered),
            **{k: float((w * v).sum() / w.sum()) for k, v in hv.items()})
    # MassBank stratified TwinCut--ensemble contrast.
    h, m, l, inst, ce, keys = cache["massbank"]
    strata = {}
    for label, mask in ([("Orbitrap", inst == 1), ("QTOF", inst == 0)] +
                        [(f"CE {CE_NAMES[k]}", ce == k) for k in range(5)]):
        if mask.sum() < 30:
            continue
        strata[label] = dict(spectra=int(mask.sum()), molecules=int(len(np.unique(keys[mask]))),
                             cascade=float(h["cascade"][mask].mean()),
                             stack40=float(h["stack40"][mask].mean()),
                             contrast=metrics.contrast(h["cascade"][mask], h["stack40"][mask], keys[mask]))
    out["massbank_strata"] = strata
    # Nearest-neighbour Morgan Tanimoto to the MassSpecGym training molecules (RDKit, radius 2, 4096 bits).
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")

    def fingerprint(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"unparsable SMILES: {smi}")
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096), Chem.MolToInchiKey(mol).split("-")[0]

    def nearest(query, pool):
        from rdkit.DataStructs import BulkTanimotoSimilarity
        return np.array([max(BulkTanimotoSimilarity(q, pool)) for q in query])

    folds = np.load(paths.data() / "massspecgym/folds.npy", mmap_mode="r")
    qmol = np.load(paths.data() / "massspecgym/query_molecule_indices.npy", mmap_mode="r")
    qids = np.load(paths.data() / "massspecgym/query_ids.npy", mmap_mode="r")
    train_mols = np.unique(qmol[qids[folds == 0]])
    with open(paths.data() / "massspecgym/molecules.jsonl", encoding="utf8") as handle:
        all_smiles = [json.loads(line) for line in handle if line.strip()]
    train = {}
    for i in train_mols:
        fp, block = fingerprint(all_smiles[int(i)])
        train.setdefault(block, fp)
    train = list(train.values())

    def targets(name):
        import gzip
        mols = {}
        with gzip.open(paths.REFERENCE / "candidates" / f"{name}.molecules.tsv.gz", "rt", encoding="utf8") as raw:
            for row in csv.DictReader(raw, delimiter="\t"):
                mols[int(row["mol"])] = row["smiles"]
        excluded = set()
        with open(paths.REFERENCE / f"{name}_queries.tsv", encoding="utf8") as raw:
            for row in csv.DictReader(raw, delimiter="\t"):
                if row["in_mist_augmentation_set"] == "1":
                    excluded.add(row["identifier"])
        chosen = []
        with gzip.open(paths.REFERENCE / "candidates" / f"{name}.lists.tsv.gz", "rt", encoding="utf8") as raw:
            for row in csv.DictReader(raw, delimiter="\t"):
                if name != "massbank" and row["identifier"] in excluded:
                    continue
                chosen.append(int(row["molecules"].split()[int(row["target_position"])]))
        unique = {}
        for i in sorted(set(chosen)):
            fp, block = fingerprint(mols[i])
            unique.setdefault(block, fp)
        return list(unique.values())

    tg = {name: targets(name) for name in ("massbank", "gnps", "gnps_fresh")}
    sims = {name: nearest(fp, train) for name, fp in tg.items()}
    earlier = tg["massbank"] + tg["gnps"]
    sims["gnps_fresh_vs_earlier"] = nearest(tg["gnps_fresh"], earlier)
    out["structural_similarity_to_train"] = {
        k: dict(n=int(len(v)), median=float(np.median(v)),
                q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                q95=float(np.quantile(v, .95)), max=float(v.max()),
                share_ge_0_8=float((v >= .8).mean()), share_ge_0_9=float((v >= .9).mean()))
        for k, v in sims.items()}
    (paths.RESULTS / "review3_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
