"""Run with the isolated RDKit runtime after prepare_review_cases.py."""
import json
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

root = Path(__file__).resolve().parent / "chemistry_review"
report = json.loads((root / "cases.json").read_text())
for case in report["cases"]:
    strings = [case["metadata"]["smiles"]] + case["prediction_smiles"]
    molecules = [Chem.MolFromSmiles(s) for s in strings]
    assert all(m is not None for m in molecules)
    formulas = [rdMolDescriptors.CalcMolFormula(m) for m in molecules]
    case["computed_structure_formulas"] = formulas
    image = Draw.MolsToGridImage(molecules, molsPerRow=3, subImgSize=(340, 240),
                                legends=["Reference", "Contrastive", "One-pass"], useSVG=True)
    (root / f"case_{case['case']}_structures.svg").write_text(image, encoding="utf8")
(root / "cases.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"drawn": len(report["cases"]), "formula_checks": [c["computed_structure_formulas"] for c in report["cases"]]}))
