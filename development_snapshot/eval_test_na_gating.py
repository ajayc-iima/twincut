"""
Test the true causal effect on Test:
Compare Compose4 baseline on Test (exact Paper Table 3 pool) vs Compose4 with w_na = 0.0,
and run the paired cluster bootstrap across the 2,995 test molecules.
Strictly under uniform tie-breaking.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, PAPER, BASE
from gemini_prior4 import prepare

R = ROOT / "results"

print("=" * 70)
print("TEST EVALUATION: ADDUCT-GATED TYPICALITY PRIOR (PAPER TABLE 3)")
print("=" * 70)

# Load test metadata and Paper pool
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    all_meta = list(csv.DictReader(f, delimiter="\t"))

folds = np.load(CACHE / "folds.npy")
test_rows = np.flatnonzero(folds == 2)
test_meta = [all_meta[i] for i in test_rows]
test_adducts = np.array([r.get("adduct", "") for r in test_meta])
test_is_na = (test_adducts == "[M+Na]+")
test_smiles = [r.get("smiles", "") for r in test_meta]

paper_counts = np.load(PAPER / "counts.npy")
paper_labels = np.load(PAPER / "labels.npy")
base = np.load(BASE / "paper/primary.npy", mmap_mode="r")
pool = np.load(PAPER / "pool.npy")
fp = np.load(PAPER / "fp.npy", mmap_mode="r")
p = np.load(WORK / "mist_v2_test_prob.npy", mmap_mode="r")
names = np.load(WORK / "data/compact/msg/test/part_00000/names.npy")
lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}
order = [lookup[r["identifier"]] for r in test_meta]

# Load typicality prior
_, z_typ, _, _ = prepare("paper")
w_typ = json.loads(open(R / "gemini_prior4_freeze.json").read())["weights"]
prior_orig = z_typ * np.where(paper_counts < 256, *w_typ).astype("f")[:, None]

N = len(paper_counts)
hits_orig = []
hits_na_zeroed = []

for i in range(N):
    n = paper_counts[i]
    y = paper_labels[i, :n]
    s = base[i, :n]
    top_k = min(n, 12)
    top = np.flatnonzero(s >= np.partition(s, max(0, n - top_k))[max(0, n - top_k)])
    mol = pool[i, top]
    u, inv = np.unique(fp[mol], axis=0, return_inverse=True)
    x = np.unpackbits(u, axis=1)
    active = x.max(0) != x.min(0)
    if active.any():
        x = x[:, active].astype("f")
        pred = p[order[i], active]
        exclusive = x.sum(1)[:, None] - x @ x.T
        wx = x * pred
        evidence = (wx.sum(1)[:, None] - wx @ x.T + 1.0) / (exclusive + 2.0)
        duel = (evidence - evidence.T).mean(1)[inv]
    else:
        duel = np.zeros(len(top), dtype=np.float32)

    s_duel = s.copy()
    s_duel[top] += 1.0 * duel
    
    # 1. Original compose4: includes prior for all
    s_orig = s_duel + prior_orig[i, :n]
    top_o = s_orig == s_orig.max()
    hits_orig.append((y & top_o).sum() / top_o.sum())

    # 2. Adduct-Gated compose4: zero out prior on [M+Na]+
    if test_is_na[i]:
        s_gated = s_duel # No typicality prior on sodium
    else:
        s_gated = s_duel + prior_orig[i, :n]
    top_g = s_gated == s_gated.max()
    hits_na_zeroed.append((y & top_g).sum() / top_g.sum())

hits_orig = np.array(hits_orig)
hits_na_zeroed = np.array(hits_na_zeroed)
diff = hits_na_zeroed - hits_orig

print(f"Test Total Queries: {N}")
print(f"Original Compose4 Test Hit@1 (Uniform Tie): {hits_orig.mean()*100:.3f}% ({hits_orig.sum():.1f} hits)")
print(f"Adduct-Gated Compose4 Test Hit@1 (Uniform):  {hits_na_zeroed.mean()*100:.3f}% ({hits_na_zeroed.sum():.1f} hits)")
print(f"Net Gain on Test:                           {diff.mean()*100:+.3f} pp ({diff.sum():+.1f} net hits)")

print(f"\nBreakdown by Adduct on Test:")
print(f"  [M+H]+:  Original={hits_orig[~test_is_na].mean()*100:.2f}% | Gated={hits_na_zeroed[~test_is_na].mean()*100:.2f}% (No change by design)")
print(f"  [M+Na]+: Original={hits_orig[test_is_na].mean()*100:.2f}% | Gated={hits_na_zeroed[test_is_na].mean()*100:.2f}% (Shift: {(hits_na_zeroed[test_is_na].mean()-hits_orig[test_is_na].mean())*100:+.2f} pp)")

# Paired bootstrap across 2,995 test molecules
unique_smiles, mol_groups = np.unique(test_smiles, return_inverse=True)
n_mols = len(unique_smiles)
mol_diffs = np.bincount(mol_groups, weights=diff)
mol_counts = np.bincount(mol_groups)

rng = np.random.default_rng(2026)
boot_gains = []
for _ in range(5000):
    draw = rng.integers(n_mols, size=n_mols)
    boot_gains.append(mol_diffs[draw].sum() / mol_counts[draw].sum())

ci_95 = np.quantile(boot_gains, [0.025, 0.975])
p_val = np.mean(np.array(boot_gains) <= 0)
print(f"\nPaired Molecule-Cluster Bootstrap 95% CI: [{ci_95[0]*100:+.3f}, {ci_95[1]*100:+.3f}] pp")
print(f"One-sided p-value (gain <= 0): {p_val:.4f}")
