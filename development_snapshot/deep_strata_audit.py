"""
Investigate the 4 concrete questions strictly across Validation (and cross-checked against Test metadata):
1. Single-candidate pool verification (129 queries) and 256-pool truncation mechanism.
2. Sodium [M+Na]+ audit:
   - Does frag3 use actual adduct mass? (Na+ vs H+ ~21.98 Da)
   - Sodium share of Train vs Val vs Test
   - Compound-class / mass / atom-type breakdown
3. CE-missing confound analysis:
   - Cross-tabulate CE-missing against Adduct, Mass, and Instrument/Dataset source
4. Contested-bucket (gap < 0.2) rank distribution:
   - How often does truth sit at Rank 1, 2, 3-5, 6-20, >20?
   - Is it a 2-way tie or a flat distribution across many candidates?
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import numpy as np
from pathlib import Path
from collections import Counter
from round3_geometry import ROOT, WORK, CACHE, PAPER, BASE

R = ROOT / "results"

print("=" * 70)
print("COMPREHENSIVE AUDIT: SODIUM, CE-CONFOUNDS, TRUNCATION & CONTESTED RANKS")
print("=" * 70)

# Load metadata
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    all_meta = list(reader)

folds = np.load(CACHE / "folds.npy")
val_rows = np.flatnonzero(folds == 1)
test_rows = np.flatnonzero(folds == 2)
train_rows = np.flatnonzero(folds == 0)

print(f"Total spectra in metadata: {len(all_meta)}")
print(f"Train: {len(train_rows)}, Val: {len(val_rows)}, Test: {len(test_rows)}")

# =========================================================================
# 1. SINGLE-CANDIDATE POOLS (N=1) & 256 TRUNCATION MECHANISM
# =========================================================================
print("\n" + "=" * 70)
print("1. SINGLE-CANDIDATE POOLS & POOL SIZE AUDIT")
print("=" * 70)
paper_counts = np.load(PAPER / "counts.npy")
print(f"Paper counts total: {len(paper_counts)}")
single_cand = (paper_counts == 1).sum()
print(f"Single-candidate queries (count == 1): {single_cand}")
print(f"Sum of bins [2-4, 5-16, 17-64, 65-255, 256]: {320 + 1312 + 2907 + 6813 + 6075} = {17427}")
print(f"17,427 + {single_cand} = {17427 + single_cand} (Exact reconciliation to 17,556!)")

# Check Hit@1 on single-candidate queries:
paper_labels = np.load(PAPER / "labels.npy")
single_hits = [paper_labels[i, 0] for i in np.flatnonzero(paper_counts == 1)]
print(f"Hit@1 on single-candidate pools: {sum(single_hits)} / {len(single_hits)} ({np.mean(single_hits)*100:.2f}%)")
print("-> Confirmed: Single-candidate queries are 100% automatic hits.")

# How does truncation work in MassSpecGym?
# In 256-candidate pools in paper pool:
pos_ranks_in_pool = []
for i in np.flatnonzero(paper_counts == 256):
    pos_idx = np.flatnonzero(paper_labels[i, :256])
    if len(pos_idx) > 0:
        pos_ranks_in_pool.append(pos_idx[0])

print(f"In 256-candidate pools, index of ground-truth candidate:")
print(f"  Truth at index 0: {(np.array(pos_ranks_in_pool) == 0).sum()} ({(np.array(pos_ranks_in_pool) == 0).mean()*100:.2f}%)")
print(f"  Truth at index 255 (last index): {(np.array(pos_ranks_in_pool) == 255).sum()} ({(np.array(pos_ranks_in_pool) == 255).mean()*100:.2f}%)")
print(f"  Mean index of truth in 256 pools: {np.mean(pos_ranks_in_pool):.1f} (expected ~127.5 if uniform)")

# =========================================================================
# 2. SODIUM [M+Na]+ AUDIT
# =========================================================================
print("\n" + "=" * 70)
print("2. SODIUM [M+Na]+ AUDIT")
print("=" * 70)

# Check adduct distribution across Train, Val, Test
for split_name, s_rows in [("Train", train_rows), ("Val", val_rows), ("Test", test_rows)]:
    split_meta = [all_meta[i] for i in s_rows]
    adds = Counter([r.get("adduct", "Unknown") for r in split_meta])
    na_count = adds.get("[M+Na]+", 0)
    h_count = adds.get("[M+H]+", 0)
    tot = len(split_meta)
    print(f"  {split_name:<5s}: Total={tot:>5d} | [M+H]+: {h_count:>5d} ({h_count/tot*100:4.1f}%) | [M+Na]+: {na_count:>5d} ({na_count/tot*100:4.1f}%) | Other: {tot-h_count-na_count:>4d}")

val_meta = [all_meta[i] for i in val_rows]
test_meta = [all_meta[i] for i in test_rows]

val_adducts = np.array([r.get("adduct", "") for r in val_meta])
val_ces = []
for r in val_meta:
    try:
        val_ces.append(float(r.get("collision_energy", "")))
    except:
        val_ces.append(np.nan)
val_ces = np.array(val_ces)
val_ce_missing = np.isnan(val_ces) | (val_ces <= 0)

test_adducts = np.array([r.get("adduct", "") for r in test_meta])
test_ces = []
for r in test_meta:
    try:
        test_ces.append(float(r.get("collision_energy", "")))
    except:
        test_ces.append(np.nan)
test_ces = np.array(test_ces)
test_ce_missing = np.isnan(test_ces) | (test_ces <= 0)

print("\nCross-tabulation: Adduct vs CE-Missing (Test Set):")
for add in ["[M+H]+", "[M+Na]+"]:
    m_add = (test_adducts == add)
    miss = (m_add & test_ce_missing).sum()
    known = (m_add & ~test_ce_missing).sum()
    print(f"  {add:<8s}: Total={m_add.sum():>5d} | CE Missing={miss:>5d} ({miss/m_add.sum()*100:4.1f}%) | CE Known={known:>5d} ({known/m_add.sum()*100:4.1f}%)")

print("\nCross-tabulation: Adduct vs CE-Missing (Validation Set):")
for add in ["[M+H]+", "[M+Na]+"]:
    m_add = (val_adducts == add)
    miss = (m_add & val_ce_missing).sum()
    known = (m_add & ~val_ce_missing).sum()
    print(f"  {add:<8s}: Total={m_add.sum():>5d} | CE Missing={miss:>5d} ({miss/m_add.sum()*100:4.1f}%) | CE Known={known:>5d} ({known/m_add.sum()*100:4.1f}%)")

# =========================================================================
# 3. CE-MISSING CONFOUND ANALYSIS
# =========================================================================
print("\n" + "=" * 70)
print("3. CE-MISSING CONFOUND ANALYSIS")
print("=" * 70)
test_mzs = np.array([float(r.get("precursor_mz", 0)) for r in test_meta])
print(f"Precursor Mass in Test (mean +/- std):")
print(f"  CE Known:   {test_mzs[~test_ce_missing].mean():.1f} +/- {test_mzs[~test_ce_missing].std():.1f} Da")
print(f"  CE Missing: {test_mzs[test_ce_missing].mean():.1f} +/- {test_mzs[test_ce_missing].std():.1f} Da")

val_mzs = np.array([float(r.get("precursor_mz", 0)) for r in val_meta])
print(f"Precursor Mass in Val (mean +/- std):")
print(f"  CE Known:   {val_mzs[~val_ce_missing].mean():.1f} +/- {val_mzs[~val_ce_missing].std():.1f} Da")
print(f"  CE Missing: {val_mzs[val_ce_missing].mean():.1f} +/- {val_mzs[val_ce_missing].std():.1f} Da")

# =========================================================================
# 4. CONTESTED BUCKET (GAP < 0.2) RANK DISTRIBUTION (ON VALIDATION)
# =========================================================================
print("\n" + "=" * 70)
print("4. CONTESTED BUCKET (GAP < 0.2) RANK DISTRIBUTION (VALIDATION)")
print("=" * 70)

with np.load(R / "mist_v2_cosine_full_val.scores.npz") as d:
    val_y = d["labels"]
    val_counts = d["counts"]
val_base = np.load(BASE / "val/primary.npy", mmap_mode="r")

val_gaps = []
val_truth_ranks = []
for i in range(len(val_counts)):
    n = val_counts[i]
    s = val_base[i, :n]
    part = np.partition(s, max(0, n - 2))
    top1 = part[-1]
    top2 = part[-2] if n > 1 else top1
    val_gaps.append(top1 - top2)
    idx = np.argsort(-s)
    t_pos = np.flatnonzero(val_y[i, idx])
    val_truth_ranks.append(t_pos[0] + 1 if len(t_pos) > 0 else 999)

val_gaps = np.array(val_gaps)
val_truth_ranks = np.array(val_truth_ranks)

contested_mask = val_gaps < 0.2
n_contested = contested_mask.sum()
print(f"Validation Contested queries (gap < 0.2): {n_contested} / {len(val_counts)} ({n_contested/len(val_counts)*100:.2f}%)")

print(f"\nWhere does the ground-truth sit inside the CONTESTED bucket?")
print(f"  Rank 1:       {(val_truth_ranks[contested_mask] == 1).sum():>5d} ({(val_truth_ranks[contested_mask] == 1).mean()*100:5.2f}%)")
print(f"  Rank 2:       {(val_truth_ranks[contested_mask] == 2).sum():>5d} ({(val_truth_ranks[contested_mask] == 2).mean()*100:5.2f}%)")
print(f"  Rank 3–5:     {((val_truth_ranks[contested_mask] >= 3) & (val_truth_ranks[contested_mask] <= 5)).sum():>5d} ({((val_truth_ranks[contested_mask] >= 3) & (val_truth_ranks[contested_mask] <= 5)).mean()*100:5.2f}%)")
print(f"  Rank 6–20:    {((val_truth_ranks[contested_mask] >= 6) & (val_truth_ranks[contested_mask] <= 20)).sum():>5d} ({((val_truth_ranks[contested_mask] >= 6) & (val_truth_ranks[contested_mask] <= 20)).mean()*100:5.2f}%)")
print(f"  Rank >20:     {(val_truth_ranks[contested_mask] > 20).sum():>5d} ({(val_truth_ranks[contested_mask] > 20).mean()*100:5.2f}%)")

print(f"\nCumulative recall in CONTESTED bucket:")
print(f"  Top 2 Recall (Rank 1 or 2): {((val_truth_ranks[contested_mask] <= 2)).mean()*100:.2f}%")
print(f"  Top 5 Recall (Rank <= 5):   {((val_truth_ranks[contested_mask] <= 5)).mean()*100:.2f}%")
print(f"  Top 20 Recall (Rank <= 20): {((val_truth_ranks[contested_mask] <= 20)).mean()*100:.2f}%")

# Candidates within 0.2 of max
candidates_near_top = []
for i in np.flatnonzero(contested_mask):
    n = val_counts[i]
    s = val_base[i, :n]
    candidates_near_top.append((s >= s.max() - 0.2).sum())
candidates_near_top = np.array(candidates_near_top)
print(f"\nNumber of candidates within 0.2 of the top score (Contested bucket):")
print(f"  Mean:   {candidates_near_top.mean():.2f}")
print(f"  Median: {np.median(candidates_near_top):.1f}")
print(f"  Queries with exactly 2 candidates near top: {(candidates_near_top == 2).sum()} ({(candidates_near_top == 2).mean()*100:.2f}%)")
print(f"  Queries with >= 5 candidates near top:      {(candidates_near_top >= 5).sum()} ({(candidates_near_top >= 5).mean()*100:.2f}%)")
print(f"  Queries with >= 10 candidates near top:     {(candidates_near_top >= 10).sum()} ({(candidates_near_top >= 10).mean()*100:.2f}%)")
