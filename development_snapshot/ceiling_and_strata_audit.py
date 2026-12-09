"""
Step 1: Check candidate-pool recall ceiling at K=1, 5, 20, 50, 100, 256 / all.
Step 2: Error analysis by stratum:
  - Collision energy (CE)
  - Adduct type
  - Precursor mass / formula size
  - Candidate pool size
  - Compound class / heavy atom count
Strictly adhering to evaluation hygiene.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, PAPER, BASE
from paper_quicksort import numpy124_argsort
from gemini_prior4 import prepare

print("=" * 70)
print("EVALUATION HYGIENE, CEILING AUDIT & STRATIFIED ERROR ANALYSIS")
print("=" * 70)

# Load metadata and test data
pool = np.load(PAPER / "pool.npy")
y = np.load(PAPER / "labels.npy")
counts = np.load(PAPER / "counts.npy")
base = np.load(BASE / "paper/primary.npy", mmap_mode="r")

# Get R4 combined scores (compose4)
duel4_exact = json.load(open("results/duel4_exact.json"))
gemini_p4 = json.load(open("results/gemini_prior4_exact.json"))
duel4_comb = json.load(open("results/duel4_combined.json"))

# Precompute Compose4 scores
# From compose4.py: base + duel4 (w=1) + prior
from duel4 import run as run_duel
# Let's load the exact duel scores
print("Precomputing Compose4 (R4 Combined) scores...")
fp = np.load(PAPER / "fp.npy", mmap_mode="r")
p = np.load(WORK / "mist_v2_test_prob.npy", mmap_mode="r")
names = np.load(WORK / "data/compact/msg/test/part_00000/names.npy")
lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}

with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    order = [lookup[r["identifier"]] for r in csv.DictReader(f, delimiter="\t") if r["fold"] == "test"]

# Load typicality prior
_, z_typ, _, _ = prepare("paper")
w_typ = json.loads(open("results/gemini_prior4_freeze.json").read())["weights"]
prior = z_typ * np.where(counts < 256, *w_typ).astype("f")[:, None]

N = len(counts)
compose4_scores = np.zeros_like(base)

for i in range(N):
    n = counts[i]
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

    s_comb = s.copy()
    s_comb[top] += 1.0 * duel
    s_comb += prior[i, :n]
    compose4_scores[i, :n] = s_comb

# 1. CANDIDATE POOL RECALL CEILING
print("\n--- 1. CANDIDATE POOL RECALL CEILING ---")
# Does the pool even contain the true label?
has_truth_in_pool = [y[i, :counts[i]].any() for i in range(N)]
total_queries = N
valid_truth_queries = sum(has_truth_in_pool)
print(f"Total Test Queries: {total_queries}")
print(f"Queries with true structure in candidate pool: {valid_truth_queries} ({valid_truth_queries/total_queries*100:.2f}%)")
print(f"Queries where truth is MISSING from candidate pool: {total_queries - valid_truth_queries} ({(total_queries - valid_truth_queries)/total_queries*100:.2f}%)")

# Measure Compose4 ranks
ranks = []
for i in range(N):
    n = counts[i]
    idx = numpy124_argsort(compose4_scores[i, :n].tolist())[::-1]
    # find where true label is
    true_positions = np.flatnonzero(y[i, idx])
    if len(true_positions) > 0:
        ranks.append(true_positions[0] + 1) # 1-based rank
    else:
        ranks.append(999999) # Not found

ranks = np.array(ranks)
for k in [1, 2, 3, 5, 10, 20, 50, 100, 256]:
    hit_k = (ranks <= k).mean()
    print(f"Compose4 Hit@{k:<3d}: {hit_k*100:.2f}% ({(ranks <= k).sum()} queries)")

print("\nRank distribution breakdown:")
print(f"  Rank 1 (Hit@1):     {(ranks == 1).sum()} ({(ranks == 1).mean()*100:.2f}%)")
print(f"  Rank 2–5:           {((ranks >= 2) & (ranks <= 5)).sum()} ({((ranks >= 2) & (ranks <= 5)).mean()*100:.2f}%)")
print(f"  Rank 6–20:          {((ranks >= 6) & (ranks <= 20)).sum()} ({((ranks >= 6) & (ranks <= 20)).mean()*100:.2f}%)")
print(f"  Rank 21–50:         {((ranks >= 21) & (ranks <= 50)).sum()} ({((ranks >= 21) & (ranks <= 50)).mean()*100:.2f}%)")
print(f"  Rank 51–100:        {((ranks >= 51) & (ranks <= 100)).sum()} ({((ranks >= 51) & (ranks <= 100)).mean()*100:.2f}%)")
print(f"  Rank >100 in pool:  {((ranks > 100) & (ranks <= 256)).sum()} ({((ranks > 100) & (ranks <= 256)).mean()*100:.2f}%)")
print(f"  Not in pool:        {(ranks > 256).sum()} ({(ranks > 256).mean()*100:.2f}%)")

# 2. STRATIFIED ERROR ANALYSIS
print("\n--- 2. STRATIFIED ERROR ANALYSIS BY COVARIATES ---")
rows = np.flatnonzero(np.load(CACHE / "folds.npy") == 2)
formula_meta = np.load(CACHE / "formula_features.npy", mmap_mode="r")[rows]
# Columns in formula_features:
# Let's inspect precursor m/z, adduct, CE from metadata.tsv
test_meta_records = []
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["fold"] == "test":
            test_meta_records.append(r)

print(f"Loaded {len(test_meta_records)} metadata records.")

# Parse collision energy, adduct, precursor m/z
ces = []
adducts = []
prec_mzs = []
for r in test_meta_records:
    # collision energy might be string like '35' or 'ramp 20-50' or empty
    ce_str = r.get("collision_energy", "").strip()
    try:
        ce_val = float(ce_str)
    except:
        ce_val = np.nan
    ces.append(ce_val)
    adducts.append(r.get("adduct", "Unknown"))
    try:
        prec_mzs.append(float(r.get("precursor_mz", 0)))
    except:
        prec_mzs.append(0.0)

ces = np.array(ces)
adducts = np.array(adducts)
prec_mzs = np.array(prec_mzs)
correct_top1 = (ranks == 1)

# A. Collision Energy stratification
print("\nA. ACCURACY BY COLLISION ENERGY (CE):")
ce_bins = [
    ("Low (<= 15 eV)", (ces > 0) & (ces <= 15)),
    ("Medium-Low (15 - 25 eV)", (ces > 15) & (ces <= 25)),
    ("Medium-High (25 - 40 eV)", (ces > 25) & (ces <= 40)),
    ("High (> 40 eV)", (ces > 40)),
    ("Missing / Non-numeric CE", np.isnan(ces) | (ces <= 0)),
]
for name, mask_ce in ce_bins:
    if mask_ce.sum() > 0:
        acc = correct_top1[mask_ce].mean()
        r2_5 = ((ranks >= 2) & (ranks <= 5))[mask_ce].mean()
        print(f"  {name:<26s}: N={mask_ce.sum():>5d} ({mask_ce.mean()*100:4.1f}%) | Hit@1 = {acc*100:5.2f}% | Rank 2-5 = {r2_5*100:5.2f}%")

# B. Adduct stratification
print("\nB. ACCURACY BY IONIZATION ADDUCT:")
from collections import Counter
adduct_counts = Counter(adducts)
for add, cnt in adduct_counts.most_common(8):
    m_add = (adducts == add)
    acc = correct_top1[m_add].mean()
    r2_5 = ((ranks >= 2) & (ranks <= 5))[m_add].mean()
    print(f"  {add:<20s}: N={cnt:>5d} ({cnt/N*100:4.1f}%) | Hit@1 = {acc*100:5.2f}% | Rank 2-5 = {r2_5*100:5.2f}%")

# C. Precursor m/z / Formula Mass stratification
print("\nC. ACCURACY BY PRECURSOR M/Z:")
mz_bins = [
    ("< 200 Da", prec_mzs < 200),
    ("200 - 350 Da", (prec_mzs >= 200) & (prec_mzs < 350)),
    ("350 - 500 Da", (prec_mzs >= 350) & (prec_mzs < 500)),
    (">= 500 Da", prec_mzs >= 500),
]
for name, m_mz in mz_bins:
    if m_mz.sum() > 0:
        acc = correct_top1[m_mz].mean()
        r2_5 = ((ranks >= 2) & (ranks <= 5))[m_mz].mean()
        print(f"  {name:<20s}: N={m_mz.sum():>5d} ({m_mz.mean()*100:4.1f}%) | Hit@1 = {acc*100:5.2f}% | Rank 2-5 = {r2_5*100:5.2f}%")

# D. Candidate Pool Size stratification
print("\nD. ACCURACY BY CANDIDATE POOL SIZE:")
pool_bins = [
    ("2 - 4 candidates", (counts >= 2) & (counts <= 4)),
    ("5 - 16 candidates", (counts >= 5) & (counts <= 16)),
    ("17 - 64 candidates", (counts >= 17) & (counts <= 64)),
    ("65 - 255 candidates", (counts >= 65) & (counts <= 255)),
    ("256 (Truncated) candidates", counts == 256),
]
for name, m_p in pool_bins:
    if m_p.sum() > 0:
        acc = correct_top1[m_p].mean()
        r2_5 = ((ranks >= 2) & (ranks <= 5))[m_p].mean()
        print(f"  {name:<28s}: N={m_p.sum():>5d} ({m_p.mean()*100:4.1f}%) | Hit@1 = {acc*100:5.2f}% | Rank 2-5 = {r2_5*100:5.2f}%")

print("\n" + "=" * 70)
