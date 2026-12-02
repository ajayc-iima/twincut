"""Train the forward model on MassSpecGym training spectra.

  python scripts/train_forward.py bundle                  # match tables for all training pairs (once, CPU)
  python scripts/train_forward.py train --seed 1051       # single-bond model (also 1052, 1053)
  python scripts/train_forward.py train --seed 1051 --two-bond   # two-bond model, starts from the single-bond 1051
Models are written to models/ (use --out-dir to keep the released ones). About 25 min per single-bond seed and
1.5 h for the two-bond model on 4 CPU cores; a GPU (--device cuda) takes minutes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402
from twoexpert.panels import panel_pairs, training_panels  # noqa: E402
from twoexpert.train import train  # noqa: E402

BUNDLE = paths.data() / "training/bundle.npz"


def make_bundle():
    split = Split("train")
    root = paths.data() / "libraries/train"
    lib, pl = BondLibrary(root / "bonds"), PairLibrary(root / "pairs")
    spec, mol, panel = panel_pairs(training_panels(split, lib))
    b = pair_bundle(spec, mol, split.conditions, split.observations(), lib, pl)
    key = spec * len(lib.ids) + mol
    order = np.argsort(key)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BUNDLE, key=key[order], pair_order=order, **b, **panel)
    print(len(spec), "training pairs,", len(panel["panel_spec_off"]) - 1, "panels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bundle", "train"])
    ap.add_argument("--seed", type=int, default=1051)
    ap.add_argument("--two-bond", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=paths.MODELS)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "bundle":
        return make_bundle()
    import torch
    torch.set_num_threads(a.threads)
    bundle = dict(np.load(BUNDLE))
    root = paths.data() / "libraries/train"
    rate_table = np.load(paths.MODELS / "rate_table.npz")
    name = f"forward_{'two' if a.two_bond else 'single'}_bond_seed{a.seed}.pt"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    init = None
    if a.two_bond:
        init = a.out_dir / "forward_single_bond_seed1051.pt"
        if not init.exists():
            init = paths.MODELS / init.name
    train(bundle, BondLibrary(root / "bonds"), PairLibrary(root / "pairs") if a.two_bond else None, rate_table, a.seed,
          a.out_dir / name, two_bond=a.two_bond, init=init, device=a.device, max_steps=a.max_steps)


if __name__ == "__main__":
    main()
