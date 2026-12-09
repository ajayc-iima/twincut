"""Render the two measured isomers and the diagnostic peak from the validation example."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CASE = ROOT/"results/graph_cut_panel.json"


def draw_molecule(case, target):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(case["target_smiles" if target else "rival_smiles"])
    selected = []
    marks = []
    if target:
        kind = case["nearest_target_then_rival"][0]["kind"]
        shift = (kind%3-1)*1.007825
        loss = 18.010565 if kind//3>=8 else 0.
        ion = {"[M+H]+":1.00727647, "[M+Na]+":22.98922070}[case["adduct"]]
        for b in mol.GetBonds():
            if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:
                continue
            mappings = []
            parts = Chem.GetMolFrags(Chem.FragmentOnBonds(mol,[b.GetIdx()],dummyLabels=[(0,0)]),
                                     asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mappings)
            for p, atom_ids in zip(parts, mappings):
                expected = Descriptors.ExactMolWt(p)+shift-loss+ion
                if abs(expected-case["nearest_target_then_rival"][0]["predicted_mz"]) < .0002:
                    selected = [i for i in atom_ids if i<mol.GetNumAtoms()]
                    marks = [b.GetIdx()]
                    break
            if marks:
                break
        assert marks, "Could not map the displayed graph hypothesis onto this molecule"
    drawer = rdMolDraw2D.MolDraw2DCairo(680, 310)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer,mol,highlightAtoms=selected,highlightBonds=marks,
                                      highlightAtomColors={i:(.66,.88,.83) for i in selected},
                                      highlightBondColors={i:(.95,.52,.2) for i in marks})
    drawer.FinishDrawing()
    sys.stdout.buffer.write(drawer.GetDrawingText())


def figure(case, chem_python):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    path = ROOT.parents[1]/"work/massspecgym_data/cache"
    with (path/"metadata.tsv").open(encoding="utf8") as f:
        i = next(i for i,r in enumerate(csv.DictReader(f,delimiter="\t")) if r["identifier"]==case["spectrum"])
    data = np.load(path/"peaks.npy",mmap_mode="r")[i]
    peaks = data[1:][(data[1:,1]>0) & (data[1:,0]<data[0,0]-1.5)]
    fig = plt.figure(figsize=(9,5.8), layout="constrained")
    grid = fig.add_gridspec(2,2,height_ratios=[1,1])
    fig.suptitle(f'Two {case["formula"]} isomers, one discriminating product ion', fontsize=16)
    for j, (stage,title) in enumerate((("target","Measured structure"),("rival","Same-formula rival"))):
        image = subprocess.check_output([chem_python, str(Path(__file__).resolve()), "--draw", stage])
        ax = fig.add_subplot(grid[0,j])
        ax.imshow(Image.open(io.BytesIO(image)))
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
    ax = fig.add_subplot(grid[1,:])
    x, y = peaks.T
    y = 100*y/y.max()
    ax.vlines(x,0,y,color="#536477",linewidth=1.7)
    j = abs(x-case["measured_mz"]).argmin()
    ax.vlines(x[j],0,y[j],color="#00776c",linewidth=3)
    ax.annotate(f'Measured {x[j]:.5f}\nPredicted {case["nearest_target_then_rival"][0]["predicted_mz"]:.5f}',
                (x[j],y[j]), xytext=(10,0),textcoords="offset points",va="top",fontsize=10)
    ax.set(xlim=(0,data[0,0]*1.06), ylim=(0,109), xlabel="Product ion m/z", ylabel="Relative intensity (%)")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"figures/graph_cut_isomer.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draw",choices=["target","rival"])
    p.add_argument("--chem-python",default=sys.executable)
    args = p.parse_args()
    case = json.loads(CASE.read_text())["illustrative_rescue"]
    if args.draw:
        draw_molecule(case,args.draw=="target")
    else:
        figure(case,args.chem_python)
