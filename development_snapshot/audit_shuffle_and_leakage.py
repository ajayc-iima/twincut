"""
Audit Task 1: Check Truth Index Across All Candidate Pools (N <= 255 and N = 256).
Check whether truth index 0 is present across non-256 pools, and run the candidate shuffle test
with pessimistic tie-breaking and reliability calibration check.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, PAPER, BASE
from paper_quicksort import numpy124_argsort

print("=" * 70)
print("AUDIT 1: CANDIDATE ORDER LEAKAGE & SHUFFLE TEST")
print("=" * 70)

# Check Paper pool
paper_labels = np.load(PAPER / "labels.npy")
paper_counts = np.load(PAPER / "counts.npy")
N_paper = len(paper_counts)

# For each pool size bin, what percentage of queries have ground truth at index 0?
bins = [
    ("N = 1", paper_counts == 1),
    ("N = 2 - 4", (paper_counts >= 2) & (paper_counts <= 4)),
    ("N = 5 - 16", (paper_counts >= 5) & (paper_counts <= 16)),
    ("N = 17 - 64", (paper_counts >= 17) & (paper_counts <= 64)),
    ("N = 65 - 255", (paper_counts >= 65) & (paper_counts <= 255)),
    ("N = 256", paper_counts == 256),
]

print("Position of Ground Truth in Paper Pool across pool size bins:")
for name, mask in bins:
    truth_at_0 = [paper_labels[i, 0] for i in np.flatnonzero(mask)]
    print(f"  {name:<15s}: N={mask.sum():>5d} | Truth at Index 0: {sum(truth_at_0):>5d} ({np.mean(truth_at_0)*100:5.2f}%)")

# Check Official v1.5 cache pool as well:
test_rows = np.flatnonzero(np.load(CACHE / "folds.npy") == 2)
with np.load(ROOT / "results/mist_v2_cosine_full_test.scores.npz") as d:
    v15_labels = d["labels"]
    v15_counts = d["counts"]

bins_v15 = [
    ("N = 1", v15_counts == 1),
    ("N = 2 - 4", (v15_counts >= 2) & (v15_counts <= 4)),
    ("N = 5 - 16", (v15_counts >= 5) & (v15_counts <= 16)),
    ("N = 17 - 64", (v15_counts >= 17) & (v15_counts <= 64)),
    ("N = 65 - 255", (v15_counts >= 65) & (v15_counts <= 255)),
    ("N = 256", v15_counts == 256),
]

print("\nPosition of Ground Truth in Official v1.5 Cache Pool across pool size bins:")
for name, mask in bins_v15:
    truth_at_0 = [v15_labels[i, 0] for i in np.flatnonzero(mask)]
    print(f"  {name:<15s}: N={mask.sum():>5d} | Truth at Index 0: {sum(truth_at_0):>5d} ({np.mean(truth_at_0)*100:5.2f}%)")

# Candidate Shuffle Test:
# Take Compose4 scores on Paper pool.
# 1. Unshuffled with NumPy 1.24 argsort (paper sort)
# 2. Unshuffled with Uniform tie-breaking
# 3. Unshuffled with Pessimistic tie-breaking (ties broken against truth)
# 4. Randomly shuffled candidate order (10 seeds) with paper sort, uniform ties, and pessimistic ties!
print("\n" + "=" * 70)
print("CANDIDATE SHUFFLE & TIE-BREAKING STRESS TEST")
print("=" * 70)

# Load Compose4 scores
# From duel4.py + gemini_prior4.py
from gemini_prior4 import prepare
import json
base = np.load(BASE / "paper/primary.npy", mmap_mode="r")
pool = np.load(PAPER / "pool.npy")
fp = np.load(PAPER / "fp.npy", mmap_mode="r")
p = np.load(WORK / "mist_v2_test_prob.npy", mmap_mode="r")
names = np.load(WORK / "data/compact/msg/test/part_00000/names.npy")
lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}
import csv
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    order = [lookup[r["identifier"]] for r in csv.DictReader(f, delimiter="\t") if r["fold"] == "test"]

_, z_typ, _, _ = prepare("paper")
w_typ = json.loads(open("results/gemini_prior4_freeze.json").read())["weights"]
prior = z_typ * np.where(paper_counts < 256, *w_typ).astype("f")[:, None]

# Compute compose4 scores
compose4_scores = np.zeros_like(base)
for i in range(N_paper):
    n = paper_counts[i]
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

# Function to compute hits under different tie-handling
def eval_ties(scores_matrix, labels_matrix, counts_arr):
    paper_hits = 0
    uniform_hits = 0
    pessimistic_hits = 0
    optimistic_hits = 0
    
    for i in range(len(counts_arr)):
        n = counts_arr[i]
        s = scores_matrix[i, :n]
        y = labels_matrix[i, :n]
        
        # Paper quicksort
        idx = numpy124_argsort(s.tolist())[::-1]
        paper_hits += y[idx[0]]
        
        # Max scores
        max_s = s.max()
        tied = s == max_s
        n_tied = tied.sum()
        truth_tied = (tied & y).sum()
        
        # Uniform tie
        uniform_hits += truth_tied / n_tied
        
        # Pessimistic tie: truth must be STRICTLY greater than all others
        # i.e. if there is a tie for 1st place with any decoy, it's a loss
        if truth_tied > 0 and n_tied == 1:
            pessimistic_hits += 1
        
        # Optimistic tie: if truth is tied for 1st, it's counted as a hit
        if truth_tied > 0:
            optimistic_hits += 1

    N = len(counts_arr)
    return {
        "paper_sort": paper_hits / N,
        "uniform_tie": uniform_hits / N,
        "pessimistic_tie": pessimistic_hits / N,
        "optimistic_tie": optimistic_hits / N,
    }

unshuffled_res = eval_ties(compose4_scores, paper_labels, paper_counts)
print("\nUnshuffled Candidate Order:")
print(f"  Paper Quicksort Hit@1:    {unshuffled_res['paper_sort']*100:.3f}% ({int(unshuffled_res['paper_sort']*N_paper)} hits)")
print(f"  Uniform Tie-Break Hit@1:  {unshuffled_res['uniform_tie']*100:.3f}%")
print(f"  Pessimistic Tie Hit@1:    {unshuffled_res['pessimistic_tie']*100:.3f}% ({int(unshuffled_res['pessimistic_tie']*N_paper)} hits)")
print(f"  Optimistic Tie Hit@1:     {unshuffled_res['optimistic_tie']*100:.3f}%")

# Now: SHUFFLE CANDIDATES RANDOMLY WITHIN EVERY QUERY (5 seeds)
print("\nRandomly Shuffled Candidate Order (5 independent permutations):")
shuf_paper = []
shuf_uniform = []
shuf_pessimistic = []

rng = np.random.default_rng(2026)
for seed_idx in range(5):
    shuf_scores = np.zeros_like(compose4_scores)
    shuf_labels = np.zeros_like(paper_labels)
    for i in range(N_paper):
        n = paper_counts[i]
        perm = rng.permutation(n)
        shuf_scores[i, :n] = compose4_scores[i, :n][perm]
        shuf_labels[i, :n] = paper_labels[i, :n][perm]
    
    res = eval_ties(shuf_scores, shuf_labels, paper_counts)
    shuf_paper.append(res["paper_sort"])
    shuf_uniform.append(res["uniform_tie"])
    shuf_pessimistic.append(res["pessimistic_tie"])
    print(f"  Seed {seed_idx+1}: Paper Sort={res['paper_sort']*100:.3f}% | Uniform Tie={res['uniform_tie']*100:.3f}% | Pessimistic={res['pessimistic_tie']*100:.3f}%")

print(f"\nMean across 5 shuffles:")
print(f"  Paper Sort:    {np.mean(shuf_paper)*100:.3f}% +/- {np.std(shuf_paper)*100:.3f}%")
print(f"  Uniform Tie:   {np.mean(shuf_uniform)*100:.3f}% +/- {np.std(shuf_uniform)*100:.3f}%")
print(f"  Pessimistic:   {np.mean(shuf_pessimistic)*100:.3f}% +/- {np.std(shuf_pessimistic)*100:.3f}%")
print(f"  Gap (Unshuffled Paper Sort vs Shuffled Paper Sort): {(unshuffled_res['paper_sort'] - np.mean(shuf_paper))*100:+.3f} pp")
print(f"  Gap (Unshuffled Uniform vs Shuffled Uniform):       {(unshuffled_res['uniform_tie'] - np.mean(shuf_uniform))*100:+.3f} pp")
