"""Two-bond training-seed variants: score every checkpoint on the cells the cascade needs.

  python scripts/score_seed_variants.py [--out data/scores/seeds] [--splits val massbank gnps] [--extra 1051r=path]

Variants are the released models/forward_two_bond_seed1051.pt ("1051") and models/seeds/forward_two_bond_seed<seed>.pt,
all trained with the paper's recipe (initialised from single-bond seed 1051). Validation cells are the control
shortlist plus every outer-fold shortlist; external cells are data/scores/<set>_shortlist.npy (scripts/shortlist.py).
Match tables are built once per chunk and shared by all models; a GPU is used when available. Writes
<out>/<split>_variants.npz and <out>/gpu_parity.json (released model against the stored two-bond scores).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, model as M, paths  # noqa: E402
from twoexpert.data import split_by_name  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402


def needed(name):
    if name == "val":
        need = np.load(paths.data() / "scores/val_shortlist.npy").copy()
        with np.load(paths.data() / "scores/val_fold_plan.npz") as plan:
            for s in plan["scores"]:
                need |= fusion.shortlist(s.astype(np.float64))
        return need
    return np.load(paths.data() / f"scores/{name}_shortlist.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=paths.data() / "scores/seeds")
    ap.add_argument("--splits", nargs="+", default=["val", "massbank", "gnps"])
    ap.add_argument("--extra", nargs="*", default=[], help="more checkpoints as name=path")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    variants = {"1051": paths.MODELS / "forward_two_bond_seed1051.pt"}
    variants.update({p.stem.rsplit("seed", 1)[1]: p for p in sorted((paths.MODELS / "seeds").glob("forward_two_bond_seed*.pt"))})
    variants.update({x.split("=", 1)[0]: Path(x.split("=", 1)[1]) for x in a.extra})
    rt = np.load(paths.MODELS / "rate_table.npz")
    models = {k: M.load(v, rt, 1051, True).to(device) for k, v in variants.items()}
    print("variants:", list(models), "device:", device, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    parity = {}
    for name in a.splits:
        t = time.time()
        split = split_by_name(name)
        obs = split.observations()
        root = paths.data() / "libraries" / name
        lib, pl = BondLibrary(root / "bonds"), PairLibrary(root / "pairs")
        need = needed(name)
        spec, col = np.nonzero(need)
        mol = lib.index(split.pool[spec, col])
        out = {k: np.full(need.shape, -np.inf, np.float32) for k in models}
        for start in range(0, len(spec), 16384):
            sl = slice(start, start + 16384)
            b = pair_bundle(spec[sl], mol[sl], split.conditions, obs, lib, pl)
            batcher = M.Batcher(b, lib, pl, device=device)
            n = len(b["spec"])
            res = {k: np.zeros(n, np.float32) for k in models}
            with torch.no_grad():
                for i in range(0, n, 512):
                    pid = np.arange(i, min(i + 512, n))
                    g, w = batcher.tensors(pid)
                    for k, m in models.items():
                        res[k][pid] = M.pair_scores(m, g, w, batcher.weight, batcher.c).float().cpu().numpy()
            for k in models:
                out[k][spec[sl], col[sl]] = res[k]
        np.savez(a.out / f"{name}_variants.npz", **out)
        with np.load(paths.data() / f"scores/{name}.npz") as r:
            stored = r["forward2_cv" if name == "val" else "forward2"]
        f = np.isfinite(stored) & np.isfinite(out["1051"])
        parity[name] = dict(cells=int(len(spec)), stored_cells_compared=int(f.sum()),
                            max_abs_diff_to_stored=float(np.abs(out["1051"][f] - stored[f]).max()),
                            seconds=round(time.time() - t))
        print(name, json.dumps(parity[name]), flush=True)
    (a.out / "gpu_parity.json").write_text(json.dumps(parity, indent=1))


if __name__ == "__main__":
    main()
