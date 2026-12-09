import os
import json
import numpy as np
import torch
from pathlib import Path

ROOT = Path('.').resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
BASE = WORK / "round3"
RESULTS = ROOT / "results"

rows = np.flatnonzero(np.load(CACHE / "folds.npy") == 2)
queries = np.load(CACHE / "query_ids.npy")[rows]
offsets = np.load(CACHE / "candidate_offsets.npy")
counts = offsets[queries+1] - offsets[queries]
indices = np.arange(256) + offsets[queries, None]
valid = np.arange(256) < counts[:, None]
idx = np.where(valid, indices, 0)
labels = valid & np.load(CACHE / "candidate_positive.npy")[idx]

EXPERTS = ("mist_v2_cosine", "mist_v2_likelihood", "mist_v2_balanced",
           "dual_epoch6", "structure_prior_v2", "nn_transfer", "fragment_evidence_v2")
FEATURES = EXPERTS + ("whiten", "whiten_cos", "soft_jaccard", "binary_tanimoto", "bitcal",
                      "frag3_ring", "frag3_rare", "frag3_precision")

print("=== STANDALONE TEST HIT@1 PER FEATURE ===")
for name in FEATURES:
    if name in EXPERTS or name.startswith("frag3_"):
        path = RESULTS / f"{name}_full_test.scores.npz"
        raw = np.load(path)["scores"]
    else:
        path = BASE / "test" / f"{name}.npy"
        raw = np.load(path)
    
    # Evaluate Hit@1
    raw = raw.astype("float32")
    raw[~valid] = -np.inf
    top_pred = torch.argsort(torch.tensor(raw), descending=True)[:, 0].numpy()
    hit1 = np.mean([labels[i, top_pred[i]] for i in range(len(rows))])
    
    # expected tie
    max_val = np.where(valid, raw, -np.inf).max(axis=1, keepdims=True)
    tied = (raw == max_val) & valid
    tie_hit1 = np.mean([(tied[i] & labels[i]).sum() / tied[i].sum() for i in range(len(rows))])
    
    print(f"{name:25s}: Hit@1 = {hit1*100:5.2f}% | Expected Tie = {tie_hit1*100:5.2f}%")
