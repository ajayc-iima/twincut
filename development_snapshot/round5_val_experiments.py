"""
Validation-First Experiment:
1. Sodium-specific background suppression / contrastive calibration:
   For [M+Na]+ queries, decoys have inflated baseline cosine (+0.036).
   Test subtractive or scaled background normalization on MIST logits/cosines for sodium.
2. Contested-cluster reranking (Delta s < 0.10):
   For queries where gap < 0.10 (where top-1 accuracy is only ~20%),
   rerank the top cluster (candidates within 0.10 of top score) using a focused pairwise duel
   with unnormalized log-odds difference or fragment evidence.
Evaluated strictly on Validation (N=19,429).
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, BASE
from collections import Counter

R = ROOT / "results"

print("=" * 70)
print("ROUND 5 VALIDATION: SODIUM CALIBRATION & CONTESTED CLUSTER RERANKING")
print("=" * 70)

# Load validation metadata
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    all_meta = list(csv.DictReader(f, delimiter="\t"))

folds = np.load(CACHE / "folds.npy")
val_rows = np.flatnonzero(folds == 1)
val_meta = [all_meta[i] for i in val_rows]
val_adducts = np.array([r.get("adduct", "") for r in val_meta])
val_is_na = (val_adducts == "[M+Na]+")

with np.load(R / "mist_v2_cosine_full_val.scores.npz") as d:
    val_y = d["labels"]
    val_counts = d["counts"]
    val_qids = d["query_ids"]

N_val = len(val_counts)
val_mask = np.arange(256) < val_counts[:, None]

# Base scores: compose4 on validation
# Base Round 3 primary + Duel 4 (w=1) + Typicality Prior
# Let's load or compute compose4 on validation
val_base = np.load(BASE / "val/primary.npy", mmap_mode="r")
fp = np.load(CACHE / "fingerprints_packed.npy", mmap_mode="r")
ids = np.load(CACHE / "candidate_indices.npy")
offsets = np.load(CACHE / "candidate_offsets.npy")
p = np.load(WORK / "mist_v2_val_prob.npy", mmap_mode="r")
names = np.load(WORK / "data/compact/msg/val/part_00000/names.npy")
lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}
order = [lookup[r["identifier"]] for r in val_meta]

# Load typicality prior for val
norm_val = np.load(ROOT / "cache_norm/norm_val.npy")
z_val = -norm_val.copy()
z_val[~val_mask] = 0
mu = (z_val.sum(1, dtype="d") / val_counts)[:, None]
z_val -= mu
z_val[~val_mask] = 0
z_val /= np.sqrt((z_val * z_val).sum(1) / val_counts).clip(1e-7)[:, None]

w_typ = json.loads(open(R / "gemini_prior4_freeze.json").read())["weights"]
val_prior = z_val * np.where(val_counts < 256, *w_typ).astype("f")[:, None]

# Compute compose4 scores on validation
print("Computing validation compose4 baseline scores...", flush=True)
val_compose4 = np.zeros_like(val_base)

for i in range(N_val):
    n = val_counts[i]
    s = val_base[i, :n]
    top_k = min(n, 12)
    top = np.flatnonzero(s >= np.partition(s, max(0, n - top_k))[max(0, n - top_k)])
    mol = ids[offsets[val_qids[i]] + top]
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
    s_comb += val_prior[i, :n]
    val_compose4[i, :n] = s_comb

def eval_uniform(scores_mat):
    hits = []
    for i in range(N_val):
        n = val_counts[i]
        s = scores_mat[i, :n]
        top = s == s.max()
        hits.append((val_y[i, :n] & top).sum() / top.sum())
    return np.array(hits)

base_val_hits = eval_uniform(val_compose4)
print(f"Validation Compose4 Baseline Hit@1 (Uniform Tie): {base_val_hits.mean()*100:.3f}% ({base_val_hits.sum():.1f} / {N_val})")
print(f"  [M+H]+ Hit@1:  {base_val_hits[~val_is_na].mean()*100:.3f}% (N={(~val_is_na).sum()})")
print(f"  [M+Na]+ Hit@1: {base_val_hits[val_is_na].mean()*100:.3f}% (N={val_is_na.sum()})")

# -------------------------------------------------------------------------
# INTERVENTION 1: ADDUCT-SPECIFIC BACKGROUND CALIBRATION ON SODIUM
# -------------------------------------------------------------------------
print("\n--- INTERVENTION 1: SODIUM ADDUCT CALIBRATION ---", flush=True)
# For sodium queries, MIST cosine and background predictions are flatter.
# Test subtracting mean candidate score or scaling background-odds on sodium queries:
# In Compose4, what if we increase typicality prior weight on sodium (since spectral signal is weaker, structural prior is more reliable)?
# What if we test w_na on typicality prior for sodium queries?
best_na_w = None
best_na_score = -1.0

for w_na in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    s_mod = val_compose4.copy()
    # Replace prior for sodium queries with w_na * z_val
    for i in np.flatnonzero(val_is_na):
        n = val_counts[i]
        # remove previous prior and add w_na * z_val
        s_mod[i, :n] = (val_compose4[i, :n] - val_prior[i, :n]) + w_na * z_val[i, :n]
    
    hits_mod = eval_uniform(s_mod)
    acc = hits_mod.mean()
    acc_na = hits_mod[val_is_na].mean()
    print(f"  Sodium Prior Weight w_na={w_na:4.2f}: Total Hit@1 = {acc*100:.3f}% (Gain: {(acc-base_val_hits.mean())*100:+.3f} pp) | [M+Na]+ Hit@1 = {acc_na*100:.2f}%")
    if acc > best_na_score:
        best_na_score = acc
        best_na_w = w_na

print(f"Best sodium prior weight on validation: {best_na_w} (Hit@1 = {best_na_score*100:.3f}%)")

# -------------------------------------------------------------------------
# INTERVENTION 2: CONTESTED CLUSTER RERANKING (Delta s < 0.10)
# -------------------------------------------------------------------------
print("\n--- INTERVENTION 2: CONTESTED CLUSTER RERANKING ---", flush=True)
# Find logit gap on compose4
val_gaps = []
for i in range(N_val):
    n = val_counts[i]
    s = val_compose4[i, :n]
    part = np.partition(s, max(0, n - 2))
    val_gaps.append(part[-1] - (part[-2] if n > 1 else part[-1]))
val_gaps = np.array(val_gaps)

print(f"Contested queries (gap < 0.10): {(val_gaps < 0.10).sum()} ({(val_gaps < 0.10).mean()*100:.2f}%)")

# For contested queries, test incorporating frag3_rare or MIST log-odds margin inside the cluster
f3_rare_val = np.load(R / "frag3_rare_full_val.scores.npz")["scores"]
f3_rare_val = np.nan_to_num(f3_rare_val, nan=0.0)

for beta in [0.05, 0.10, 0.15, 0.20, 0.30]:
    s_cluster = val_compose4.copy()
    for i in np.flatnonzero(val_gaps < 0.10):
        n = val_counts[i]
        s = s_cluster[i, :n]
        # Find candidates within 0.10 of max
        cluster = s >= (s.max() - 0.10)
        s[cluster] += beta * f3_rare_val[i, :n][cluster]
        s_cluster[i, :n] = s

    hits_c = eval_uniform(s_cluster)
    acc_c = hits_c.mean()
    print(f"  Contested Cluster Boost beta={beta:4.2f}: Total Hit@1 = {acc_c*100:.3f}% (Gain: {(acc_c-base_val_hits.mean())*100:+.3f} pp, +{int((acc_c-base_val_hits.mean())*N_val)} net hits)")
