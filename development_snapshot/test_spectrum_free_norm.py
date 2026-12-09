import os
import json
import numpy as np
import torch
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve

ROOT = Path('.').resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
PAPER = WORK / "paper_table3"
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
packed = np.load(CACHE / "fingerprints_packed.npy", mmap_mode="r")
allids = np.load(CACHE / "candidate_indices.npy", mmap_mode="r")

print("Computing spectrum-free Mahalanobis self-norm for test candidates...")
norm_scores = np.full((len(rows), 256), -np.inf, dtype=np.float32)

groups = {}
for i, q in enumerate(queries):
    block = allids[offsets[q]:offsets[q+1]]
    groups.setdefault(block.tobytes(), []).append((i, block))

for b_bytes, items in groups.items():
    mol = items[0][1]
    fp = packed[mol]
    unique, inverse = np.unique(fp, axis=0, return_inverse=True)
    binary = np.unpackbits(unique, axis=1).astype("float32")
    freq = binary.mean(0)
    active = (freq > 0) & (freq < 1)
    if active.any():
        freq_act = freq[active]
        scale = (.04 + freq_act * (1 - freq_act)) ** (-.25)
        x = (binary[:, active] - freq_act) * scale
        gram = x @ x.T
        ridge = max(1., .65 * np.trace(gram) / len(gram))
        system = gram.copy()
        system.flat[::len(gram)+1] += ridge
        cf = cho_factor(system, check_finite=False)
        self_norm = cho_solve(cf, gram, check_finite=False).diagonal().clip(0)
        norm_cand = self_norm[inverse]
    else:
        norm_cand = np.zeros(len(mol), dtype=np.float32)
    
    for row_idx, _ in items:
        # What if higher norm is preferred? What if lower norm is preferred?
        norm_scores[row_idx, :len(mol)] = norm_cand

# Let's test both positive norm and negative norm (atypical vs typical)
for sign, name in [(1.0, "High self-norm (atypical)"), (-1.0, "Low self-norm (typical)")]:
    s = sign * norm_scores
    s[~valid] = -np.inf
    top_pred = torch.argsort(torch.tensor(s), descending=True)[:, 0].numpy()
    hit1 = np.mean([labels[i, top_pred[i]] for i in range(len(rows))])
    
    max_val = np.where(valid, s, -np.inf).max(axis=1, keepdims=True)
    tied = (s == max_val) & valid
    tie_hit1 = np.mean([(tied[i] & labels[i]).sum() / tied[i].sum() for i in range(len(rows))])
    print(f"Spectrum-Free {name}: Hit@1 = {hit1*100:.2f}%, Expected Tie = {tie_hit1*100:.2f}%")
