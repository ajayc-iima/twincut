"""
Audit Task 4: Cluster-Recall Ceiling for Contested Queries (gap < 0.2).
For various thresholds tau (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
Measure:
1. What fraction of contested queries have the truth inside the cluster {c : s_c >= s_max - tau}?
2. What is the average cluster size (number of candidates in the cluster)?
3. What is the maximum possible Hit@1 gain if an oracle reranked every cluster perfectly?
Evaluated on Validation.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from pathlib import Path
from round3_geometry import ROOT, BASE

R = ROOT / "results"

print("=" * 70)
print("AUDIT 4: CLUSTER-RECALL CEILING FOR CONTESTED QUERIES (VALIDATION)")
print("=" * 70)

with np.load(R / "mist_v2_cosine_full_val.scores.npz") as d:
    val_y = d["labels"]
    val_counts = d["counts"]

val_base = np.load(BASE / "val/primary.npy", mmap_mode="r")

val_gaps = []
for i in range(len(val_counts)):
    n = val_counts[i]
    s = val_base[i, :n]
    part = np.partition(s, max(0, n - 2))
    val_gaps.append(part[-1] - (part[-2] if n > 1 else part[-1]))
val_gaps = np.array(val_gaps)

contested_mask = val_gaps < 0.2
n_contested = contested_mask.sum()
print(f"Total Validation Queries: {len(val_counts)}")
print(f"Contested Queries (gap < 0.2): {n_contested} ({n_contested/len(val_counts)*100:.2f}%)")

# Base Hit@1 on contested queries
base_contested_hits = []
for i in np.flatnonzero(contested_mask):
    n = val_counts[i]
    s = val_base[i, :n]
    top = s == s.max()
    base_contested_hits.append((val_y[i, :n] & top).sum() / top.sum())
base_acc = np.mean(base_contested_hits)
print(f"Base Hit@1 inside contested queries: {base_acc*100:.2f}% ({int(base_acc * n_contested)} hits)")

print("\nCluster Recall Ceiling across bandwidth thresholds tau:")
print(" tau   | Oracle Cluster Recall | Mean Cluster Size | Extra Hits Available | Max Total Val Hit@1 Gain")
print("-------|-----------------------|-------------------|----------------------|-------------------------")

for tau in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    cluster_recalls = []
    cluster_sizes = []
    for i in np.flatnonzero(contested_mask):
        n = val_counts[i]
        s = val_base[i, :n]
        cluster = s >= (s.max() - tau)
        cluster_recalls.append((cluster & val_y[i, :n]).any())
        cluster_sizes.append(cluster.sum())
    
    rec = np.mean(cluster_recalls)
    sz = np.mean(cluster_sizes)
    extra_hits = int(rec * n_contested - base_acc * n_contested)
    overall_val_gain = (extra_hits / len(val_counts)) * 100
    print(f" {tau:4.2f}  |        {rec*100:5.2f}%         |       {sz:4.1f}        |       +{extra_hits:>4d}         |       {overall_val_gain:+5.2f} pp")
