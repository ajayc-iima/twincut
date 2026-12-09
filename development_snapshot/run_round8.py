"""Replay the frozen formula-known retrieval experiment with the project data cache."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from round8_evaluate import FREEZE, ROOT, WORK, digest


def run(script, *args, python=sys.executable):
    subprocess.run([str(python), str(ROOT/script), *args], cwd=ROOT, check=True)


def restore(source, dest):
    if dest.is_file():
        if digest(source) != digest(dest):
            raise ValueError(f"Cached artifact differs from the saved project version: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-scores", action="store_true", help="Recompute every round-eight candidate score.")
    parser.add_argument("--rdkit-python", type=Path, default=WORK/"chem_python_x64/python.exe")
    args = parser.parse_args()
    choice = json.loads(FREEZE.read_text())["choices"]
    if not (WORK/"round6/paper/round4.npy").exists():
        run("round6_baseline.py", "paper")
    checkpoints = {
        ROOT/"references/discord8/model.pt": WORK/"discord8/model.pt",
        ROOT/"references/ion_topology8.pt": WORK/"ion8/encoder.pt",
        ROOT/"references/chemical_neighbors8.ubj": WORK/"density8/neighbors/model.ubj",
    }
    for source, dest in checkpoints.items():
        restore(source, dest)
    # The tournament's project record also includes diagnostics alongside the fitted weight.
    for source, dest in [
        (ROOT/"results/discord8_freeze.json", WORK/"discord8/freeze.json"),
        (ROOT/"results/ion_topology8_validation.json", WORK/"ion8/validation.json"),
        (ROOT/"results/chemical_neighbors8_validation.json", WORK/"density8/neighbors/freeze.json"),
    ]:
        if not dest.exists():
            restore(source, dest)
    def needed(paths):
        return args.rebuild_scores or any(not (WORK/p).is_file() for p in paths)
    if choice["tournament"] and needed(["discord8/paper_delta.npy"]):
        run("discord8.py", "paper")
    if (choice["response"] or choice["adduct"]) and needed([f"response8/paper/{n}.npy" for n in ("ions","losses","spacing","adduct")]):
        run("ion_response8.py", "paper")
    if choice["topology"] and needed(["ion8/paper.npy"]):
        if not (WORK/"ion8/paper_features.npz").is_file():
            python = args.rdkit_python if args.rdkit_python.is_file() else Path(sys.executable)
            run("ion8.py","prepare","paper", python=python)
        run("ion8.py","score","paper")
    if choice["second_view"] and needed(["views8/paper/view_delta.npy", "views8/paper/fragment_delta.npy"]):
        run("peak_views8.py","paper","all")
    elif choice["fragment_contrast"] and needed(["views8/paper/fragment_delta.npy"]):
        run("peak_views8.py","paper","contrast")
    if needed(["density8/neighbors/paper.npy"]):
        run("chem_neighbors8.py","paper")
    run("round8_evaluate.py", "paper")


if __name__ == "__main__":
    main()
