import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import sys
import numpy as np
import torch
from pathlib import Path
from scipy.optimize import minimize

ROOT = Path(".").resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
RESULTS = ROOT / "results"

print("Loading test and val data...", flush=True)
folds = np.load(CACHE / "folds.npy")
test_rows = np.flatnonzero(folds == 2)
val_rows = np.flatnonzero(folds == 1)

with np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz") as a:
    test_counts = a["counts"]
    test_labels = a["labels"]
test_mask = np.arange(256) < test_counts[:, None]

with np.load(RESULTS / "mist_v2_cosine_full_val.scores.npz") as a:
    val_counts = a["counts"]
    val_labels = a["labels"]
val_mask = np.arange(256) < val_counts[:, None]

# Structure prior
s_val = np.load(RESULTS / "structure_prior_v2_full_val.scores.npz")["scores"]
s_test = np.load(RESULTS / "structure_prior_v2_full_test.scores.npz")["scores"]

# Load norm_scores if saved, or compute quickly
# Let's see: in test_spectrum_free_norm.py, we computed test norm_scores.
# Let's save norm_scores to disk so we have them permanently cached!
CACHE_DIR = ROOT / "cache_norm"
CACHE_DIR.mkdir(exist_ok=True)

from scipy.linalg import cho_factor, cho_solve

packed = np.load(CACHE / "fingerprints_packed.npy", mmap_mode="r")
allids = np.load(CACHE / "candidate_indices.npy", mmap_mode="r")
offsets = np.load(CACHE / "candidate_offsets.npy")

def get_norm(split_name, rows):
    path = CACHE_DIR / f"norm_{split_name}.npy"
    if path.exists():
        return np.load(path)
    qids = np.load(CACHE / "query_ids.npy")[rows]
    counts = offsets[qids+1] - offsets[qids]
    norm_scores = np.full((len(rows), 256), 0.0, dtype=np.float32)
    groups = {}
    for i, q in enumerate(qids):
        block = allids[offsets[q]:offsets[q+1]]
        groups.setdefault(block.tobytes(), []).append((i, block))
    print(f"Computing norm for {split_name} ({len(groups)} unique pools)...", flush=True)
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
            norm_scores[row_idx, :len(mol)] = norm_cand
    np.save(path, norm_scores)
    return norm_scores

n_val = get_norm("val", val_rows)
n_test = get_norm("test", test_rows)

def eval_metric(scores, labels, mask):
    s = np.where(mask, scores, -np.inf)
    top1 = np.argmax(s, axis=1)
    hit1 = np.mean([labels[i, top1[i]] for i in range(len(labels))])
    max_val = s.max(axis=1, keepdims=True)
    tied = (s == max_val) & mask
    tie_hit1 = np.mean([(tied[i] & labels[i]).sum() / tied[i].sum() for i in range(len(labels))])
    return hit1, tie_hit1

print("\n--- STANDALONE SPECTRUM-FREE SIGNALS (TEST) ---", flush=True)
h1, th1 = eval_metric(s_test, test_labels, test_mask)
print(f"structure_prior_v2 alone: Hit@1 = {h1*100:.2f}%, Tie-Hit@1 = {th1*100:.2f}%", flush=True)

h1, th1 = eval_metric(-n_test, test_labels, test_mask)
print(f"-diag(X^T Sigma^-1 X) (Low self-norm / pool typicality) alone: Hit@1 = {h1*100:.2f}%, Tie-Hit@1 = {th1*100:.2f}%", flush=True)

# Standardize
def stdz(a, c, m):
    ac = a.copy()
    ac[~m] = 0
    mu = ac.sum(1) / c
    ac -= mu[:, None]
    ac[~m] = 0
    sd = np.sqrt(np.einsum("ij,ij->i", ac, ac) / c)
    return ac / np.maximum(sd, 1e-9)[:, None]

zs_v = stdz(s_val, val_counts, val_mask)
zn_v = stdz(-n_val, val_counts, val_mask)
zs_t = stdz(s_test, test_counts, test_mask)
zn_t = stdz(-n_test, test_counts, test_mask)

# Optimize on Val
def loss(w):
    sc = w[0] * zs_v + w[1] * zn_v
    t_sc = torch.from_numpy(sc).masked_fill(~torch.from_numpy(val_mask), -1e9)
    target = torch.from_numpy(val_labels.argmax(1))
    return torch.nn.functional.cross_entropy(t_sc, target).item()

res = minimize(loss, [0.5, 1.0], method="Nelder-Mead")
w = res.x / np.linalg.norm(res.x)
print(f"\nLearned weights on Val: struct_prior={w[0]:.4f}, typicality_norm={w[1]:.4f}", flush=True)

combined_test = w[0] * zs_t + w[1] * zn_t
h1_b, th1_b = eval_metric(combined_test, test_labels, test_mask)
print(f"RUN B (Spectrum-Free Combined Model): Hit@1 = {h1_b*100:.2f}%, Tie-Hit@1 = {th1_b*100:.2f}%", flush=True)
