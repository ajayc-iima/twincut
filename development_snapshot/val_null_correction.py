"""
Validation-only test of SEQUEST-style shifted-offset null correction on frag3.
Pure numpy/tensor version using pre-extracted candidate fragments.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, BASE

R = ROOT / "results"

print("=" * 70)
print("SEQUEST-STYLE SHIFTED-OFFSET NULL CORRECTION (VALIDATION ONLY)")
print("=" * 70)

# Load validation metadata and baseline primary scores
with np.load(R / "mist_v2_cosine_full_val.scores.npz") as d:
    q = d["query_ids"]
    y = d["labels"]
    counts = d["counts"]

base = np.load(BASE / "val/primary.npy", mmap_mode="r")
print(f"Loaded {len(counts)} validation queries.")

# Let's inspect frag3_rare and frag3_precision on validation
f3_rare_val = np.load(R / "frag3_rare_full_val.scores.npz")["scores"]
f3_prec_val = np.load(R / "frag3_precision_full_val.scores.npz")["scores"]

# Calculate score gap (Delta Cn style feature from SEQUEST) on base logits
delta_cn = []
for i in range(len(counts)):
    n = counts[i]
    s = base[i, :n]
    part = np.partition(s, max(0, n - 2))
    top1 = part[-1]
    top2 = part[-2] if n > 1 else top1
    gap = top1 - top2
    delta_cn.append(gap)

delta_cn = np.array(delta_cn)
print(f"Mean logit gap (top 1 vs top 2): {delta_cn.mean():.4f}")
print(f"Contested queries (gap < 0.2): {(delta_cn < 0.2).mean()*100:.2f}%")
print(f"Highly confident queries (gap > 1.0): {(delta_cn > 1.0).mean()*100:.2f}%")

# Let's inspect accuracy on contested vs confident queries:
top1_pred = np.argmax(base, axis=1)
correct = np.array([y[i, top1_pred[i]] for i in range(len(counts))])
print(f"Base Hit@1 on Contested queries (gap < 0.2, N={(delta_cn < 0.2).sum()}): {correct[delta_cn < 0.2].mean()*100:.2f}%")
print(f"Base Hit@1 on Confident queries (gap > 1.0, N={(delta_cn > 1.0).sum()}): {correct[delta_cn > 1.0].mean()*100:.2f}%")
