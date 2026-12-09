"""Render a corrected and a harmed test identification after freezing the model."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"results"
OUT = ROOT/"chemistry_review_v2"
CACHE = Path(os.getenv("MASSSPECGYM_DATA_DIR",ROOT.parents[1]/"work/massspecgym_data"))/"cache"


def run():
    OUT.mkdir(exist_ok=True)
    rows = json.loads((RESULTS/"stack_v2_full_test.json").read_text())["per_spectrum"]
    # Choose the first eligible case in a fixed random permutation in each direction.
    rng = np.random.default_rng(737)
    chosen = {}
    for i in rng.permutation(len(rows)):
        r = rows[i]
        if r["candidates"]<16 or r["top_score_ties"]>1:
            continue
        direction = r["hit@1"] - r["without_fragment_hit1"]
        if direction and direction not in chosen:
            chosen[direction]=r
        if len(chosen)==2:
            break
    load = lambda name: np.load(CACHE/(name+".npy"),mmap_mode="r")
    mol_index = load("query_molecule_indices")
    records = {}
    for sign,r in chosen.items():
        records[r["row"]] = dict(direction="gained" if sign>0 else "lost",true_id=int(mol_index[r["query"]]),
                                  predicted_id=int(r["prediction_molecule"]), candidates=r["candidates"])
    with (CACHE/"metadata.tsv").open(encoding="utf8") as f:
        for i,meta in enumerate(csv.DictReader(f,delimiter="\t")):
            if i in records:
                records[i].update({k:meta[k] for k in ("identifier","formula","adduct","instrument_type","collision_energy")})
    required={r[k] for r in records.values() for k in ("true_id","predicted_id")}
    with (CACHE/"molecule_smiles.jsonl").open(encoding="utf8") as f:
        molecules={i:json.loads(s) for i,s in enumerate(f) if i in required}
    lines=["# What changed when the fragment evidence entered the ranker?", "",
           "The full model and the comparison model each fitted their weights on validation. "
           "These examples show disagreements between them on test spectra. To sample examples, the script shuffles the test rows with seed 737 and takes the first eligible case in each direction. It requires at least 16 candidates and a unique winning score for the full model.", ""]
    peaks=load("peaks")
    for idx,r in records.items():
        mols=[Chem.MolFromSmiles(molecules[r[k]]) for k in ("true_id","predicted_id")]
        img=Draw.MolsToGridImage(mols,molsPerRow=2,subImgSize=(340,240),legends=["Recorded structure","Full model top choice"],useSVG=True)
        name=r["identifier"]+".svg"
        (OUT/name).write_text(img,encoding="utf8")
        ions=peaks[idx,1:]
        order=ions[:,1].argsort()[::-1]
        mz=", ".join(f"{ions[j,0]:.4f}" for j in order[:5] if ions[j,1]>0)
        lines.extend([f"## {r['identifier']}", "",f"The full model {r['direction']} a correct top-one identification. Formula **{r['formula']}**, adduct {r['adduct']}, {r['candidates']} candidates. The five most intense available product-ion peaks are at m/z {mz}.","",f"![Reference and prediction]({name})",""])
    lines.extend(["The fragment score checks mass compatibility after one or two non-ring bond cuts. Rearrangements, ring cleavages and alternative ion chemistry can yield additional explanations. A chemist can use these examples to assess which proposed cleavages deserve experimental follow-up."])
    (OUT/"REVIEW.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    run()
