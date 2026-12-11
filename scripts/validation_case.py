"""Extract the paper's illustrated validation query from the prepared data, graph libraries and OOF rankings.

Run after validation scoring using the project RDKit environment. The figures use saved vector drawings so
the ordinary plotting step needs only the small result bundle. This example was selected after evaluation.

For every measured peak the bundle also records one admissible graph piece of each candidate whose mass lies
inside the model's 5-sigma window (a single-cut piece when one exists, otherwise a two-cut piece; the smallest
mass error wins). A piece is a mass match permitted by the hypothesis rules. It is not an assigned pathway.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths
from twoexpert.library import WATER, BondLibrary, PairLibrary, read_smiles
from twoexpert.spectra import PROTON

QUERY = "MassSpecGymID0237093"


def draw(mol, small=False, font=14, line=1.3):
    """Vector drawing and the drawing coordinates of every atom (for highlights added when plotting).
    The small drawing keeps atom labels legible when a structure is shown at thumbnail size."""
    pen = rdMolDraw2D.MolDraw2DSVG(200, 93) if small else rdMolDraw2D.MolDraw2DSVG(320, 148)
    pen.drawOptions().useBWAtomPalette()
    pen.drawOptions().clearBackground = False
    if small:
        pen.drawOptions().fixedFontSize = font
        pen.drawOptions().bondLineWidth = line
    rdMolDraw2D.PrepareAndDrawMolecule(pen, mol)
    pen.FinishDrawing()
    coords = [[round(c, 2) for c in pen.GetDrawCoords(i)] for i in range(mol.GetNumAtoms())]
    return dict(svg=pen.GetDrawingText(), atom_xy=coords)


def piece(mol, cuts, start):
    """Atoms connected to `start` once the cut bonds are removed."""
    cut = {frozenset(c) for c in cuts}
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for b in mol.GetAtomWithIdx(a).GetNeighbors():
            j = b.GetIdx()
            if frozenset((a, j)) not in cut and j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def formula(mol, atoms, shift, water):
    """Hill formula of a retained piece after its hydrogen shift and optional water loss."""
    count = {}
    for i in atoms:
        a = mol.GetAtomWithIdx(i)
        count[a.GetSymbol()] = count.get(a.GetSymbol(), 0) + 1
        count["H"] = count.get("H", 0) + a.GetTotalNumHs()
    count["H"] = count.get("H", 0) + shift - 2 * water
    count["O"] = count.get("O", 0) - water
    order = [e for e in ("C", "H") if count.get(e)] + sorted(e for e in count if e not in "CH" and count[e])
    return "".join(e + (str(count[e]) if count[e] > 1 else "") for e in order)


def main():
    root = paths.data()
    raw = root / "massspecgym"

    def array(name):
        return np.load(raw / f"{name}.npy", mmap_mode="r")

    with (raw / "metadata.tsv").open(encoding="utf8", newline="") as file:
        index, row = next((i, r) for i, r in enumerate(csv.DictReader(file, delimiter="\t")) if r["identifier"] == QUERY)
    val_indices = np.flatnonzero(array("folds") == 1)
    j, = np.flatnonzero(val_indices == index)
    assert row["fold"] == "val" and row["adduct"] == "[M+H]+"
    q = array("query_ids")[index]
    lo, hi = array("candidate_offsets")[q:q+2]
    ids = array("candidate_indices")[lo:hi]
    labels = array("candidate_positive")[lo:hi]
    with np.load(root / "scores/val.npz") as v, np.load(root / "scores/val_oof.npz") as scores:
        assert v["keys"][j] == row["inchikey"] and np.array_equal(v["labels"][j, :len(ids)], labels)
        s1, single, final = (scores[k][j, :len(ids)] for k in ("stage1", "single", "final"))
        shortlist = scores["shortlist"][j, :len(ids)]
    target, = np.flatnonzero(labels)
    rival = s1.argmax()
    assert shortlist[target] and shortlist[rival] and final.argmax() == target and rival != target
    selected = sorted([int(ids[target]), int(ids[rival])])
    smiles = dict(zip(selected, read_smiles(raw / "molecules.jsonl", selected)))
    singles = BondLibrary(root / "libraries/val/bonds")
    pairs = PairLibrary(root / "libraries/val/pairs")
    peak = array("peaks")[index, 1:]
    precursor = float(row["precursor_mz"])
    peak = peak[(peak[:, 0] > 0) & (peak[:, 0] < precursor-1.5) & (peak[:, 1] > 0)]
    masses = peak[:, 0].astype(float)
    sigma = np.maximum(.0025, masses * 12e-6)
    mol_records = {}
    for name, col in (("target", target), ("rival", rival)):
        mid = int(ids[col])
        mol = Chem.MolFromSmiles(smiles[mid])
        assert rdMolDescriptors.CalcMolFormula(mol) == row["formula"]
        ranks = []
        for scores in (s1, single, final):
            assert np.isfinite(scores[col]) and (scores == scores[col]).sum() == 1
            ranks.append(int((scores > scores[col]).sum()+1))
        record = dict(smiles=smiles[mid], inchikey14=Chem.MolToInchiKey(mol)[:14], ranks=ranks)
        idx = int(singles.index(np.array([mid]))[0])
        assert pairs.ids[idx] == singles.ids[idx] == mid
        a, b = singles.hyp[idx:idx+2]
        c, e = pairs.off[idx:idx+2]

        def matches(hyp):
            """[peaks, hypotheses] mass errors in Da where the hypothesis is admissible and inside 5 sigma."""
            mz = np.asarray(hyp, dtype=float) + PROTON
            error = masses[:, None] - mz
            ok = (mz < precursor-1.5) & (np.abs(error) <= 5 * sigma[:, None])
            return np.where(ok, error, np.nan)

        one, two = matches(singles.mass[a:b]), matches(pairs.mass[c:e])
        has_one, has_two = np.isfinite(one).any(axis=1), np.isfinite(two).any(axis=1)
        pieces = []
        for p in np.flatnonzero(has_one | has_two):
            error = one[p] if has_one[p] else two[p]
            h = int(np.nanargmin(np.abs(error)))
            if has_one[p]:
                kind = int(singles.kind[a+h])
                cuts = [[int(singles.ret[a+h]), int(singles.lost[a+h])]]
                detail = dict(cuts=1, route="single", shift=kind % 3 - 1, water_loss=kind // 3 >= 8)
            else:
                kind = int(pairs.kind[c+h])
                r1, l1, r2, l2 = map(int, pairs.atoms[c+h])
                cuts = [[r1, l1], [r2, l2]]
                detail = dict(cuts=2, route=("bridge", "ring")[kind // 15], shift=2 * (kind % 3 - 1), water_loss=False)
            atoms = piece(mol, cuts, cuts[0][0])
            assert all(r in atoms and l not in atoms for r, l in cuts)
            pieces.append(dict(peak=int(p), mz=round(float(masses[p]), 4), **detail,
                               formula=formula(mol, atoms, detail["shift"], detail["water_loss"]),
                               mass_error_mda=round(1000 * float(error[h]), 2),
                               mass_error_sigma=round(float(error[h] / sigma[p]), 2),
                               admissible_matches=int(np.isfinite(error).sum()), atoms=atoms, cut_bonds=cuts))
        if name == "target":
            assert Chem.MolToInchiKey(mol)[:14] == row["inchikey"]
            # one hypothesis of each class for the method schematic; the bridge pair need not match a peak
            between = [h for h in range(c, e) if pairs.kind[h] // 15 == 0 and pairs.kind[h] % 3 == 1]
            r1, l1, r2, l2 = map(int, pairs.atoms[max(between, key=lambda h: pairs.mass[h])])
            record["examples"] = dict(
                single=max((p for p in pieces if p["cuts"] == 1), key=lambda p: len(p["atoms"])),
                bridge=dict(cuts=2, route="bridge", atoms=piece(mol, [[r1, l1], [r2, l2]], r1),
                            cut_bonds=[[r1, l1], [r2, l2]]),
                ring=next(p for p in pieces if p["peak"] == int(peak[:, 1].argmax())))
            assert record["examples"]["ring"]["route"] == "ring"
        record.update(single_match=has_one.tolist(), additional_two_cut_match=(has_two & ~has_one).tolist(),
                      pieces=pieces)
        mol_records[name] = dict(**record, **draw(mol), small=draw(mol, small=True),
                                 thumb=draw(mol, small=True, font=22, line=1.7),
                                 bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()])
    record = dict(identifier=QUERY, formula=row["formula"], precursor_mz=precursor, adduct=row["adduct"],
                  n_candidates=len(ids), n_shortlisted=int(shortlist.sum()),
                  peaks=peak.astype(float).tolist(), candidates=mol_records)
    (paths.RESULTS / "validation_case.json").write_text(json.dumps(record, indent=1)+"\n", encoding="utf8")
    for name, d in mol_records.items():
        print(name, d["smiles"], d["ranks"], sum(d["single_match"]), sum(d["additional_two_cut_match"]))
        for p in d["pieces"]:
            print("  ", p["mz"], p["route"], f"{p['shift']:+d}H", "-H2O" if p["water_loss"] else "", p["formula"],
                  p["mass_error_mda"], "mDa;", p["admissible_matches"], "match(es);", len(p["atoms"]), "atoms")


if __name__ == "__main__":
    main()
