import os
import json
import numpy as np
import torch
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(".").resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
PAPER = WORK / "paper_table3"
BASE = WORK / "round3"
RESULTS = ROOT / "results"

print("--- Step 1: Loading test metadata and splits ---")
folds = np.load(CACHE / "folds.npy")
test_rows = np.flatnonzero(folds == 2)
val_rows = np.flatnonzero(folds == 1)

with np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz") as a:
    test_meta = {k: a[k] for k in ("counts", "labels", "query_ids")}
n_test = len(test_rows)
test_mask = np.arange(256) < test_meta["counts"][:, None]

with np.load(RESULTS / "mist_v2_cosine_full_val.scores.npz") as a:
    val_meta = {k: a[k] for k in ("counts", "labels", "query_ids")}
n_val = len(val_rows)
val_mask = np.arange(256) < val_meta["counts"][:, None]

# Import Refiner architecture
from round3_train import Refiner, batch, FEATURES, P

def eval_scores(scores, labels, mask):
    s = np.where(mask, scores, -np.inf)
    top1 = np.argmax(s, axis=1)
    hit1 = np.mean([labels[i, top1[i]] for i in range(len(labels))])
    max_val = s.max(axis=1, keepdims=True)
    tied = (s == max_val) & mask
    tie_hit1 = np.mean([(tied[i] & labels[i]).sum() / tied[i].sum() for i in range(len(labels))])
    return hit1, tie_hit1

print("--- Step 2: Evaluating Frozen Neural Model on Test ---")
neural_state = torch.load("references/round3/neural.pt", weights_only=False)
model = Refiner(width=24)
model.load_state_dict(neural_state)
model.eval()

# Load test z and evaluate
test_z = np.lib.format.open_memmap(BASE / "test/z.npy", mode="r", dtype="float32", shape=(P, n_test, 256))
# Context
test_context = np.load(BASE / "test/context.npy") if (BASE / "test/context.npy").exists() else None
if test_context is None:
    # compute context as in round3_train.py
    from stack_v2 import gates
    peaks = np.load(CACHE / "peaks.npy", mmap_mode="r")[test_rows]
    meta = np.load(CACHE / "formula_features.npy", mmap_mode="r")[test_rows]
    ctx = np.stack([gates(test_meta["counts"]), np.log1p((peaks[:,1:,1]>0).sum(1))/4,
                    meta[:,119], meta[:,121], meta[:,122], meta[:,124], meta[:,125]], axis=1)
    arr0 = np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz")["scores"]
    v = np.where(test_mask, arr0, -np.inf)
    peak = v.max(1)
    test_context = np.column_stack([ctx, peak, ((v>=peak[:,None]-.03)&test_mask).sum(1)/test_meta["counts"]]).astype("float32")

test_scores = np.empty((n_test, 256), dtype=np.float32)
for start in range(0, n_test, 64):
    rows = np.arange(start, min(start+64, n_test))
    with torch.no_grad():
        bx = torch.from_numpy(np.ascontiguousarray(test_z[:, rows].transpose(1, 2, 0)))
        bctx = torch.from_numpy(test_context[rows])
        bmask = torch.from_numpy(test_mask[rows])
        test_scores[rows] = model(bx, bctx, bmask).numpy()

h1, th1 = eval_scores(test_scores, test_meta["labels"], test_mask)
print(f"Verified Round 3 Neural Test Hit@1: {h1*100:.2f}%, Tie-Hit@1: {th1*100:.2f}%")

print("\n--- Step 3: Run A - Spectrum-Shuffled Control ---")
# Shuffle spectra across test queries (query i gets spectral features of query perm[i])
# To do this cleanly: permute the spectral inputs across queries
rng = np.random.default_rng(2026)
perm = rng.permutation(n_test)
# Fix fixed points
for i in range(n_test):
    if perm[i] == i:
        sw = (i + 1) % n_test
        perm[i], perm[sw] = perm[sw], perm[i]

# If we shuffle the candidate-level features that depend on spectrum:
# In test_z: features (P, n, 256).
# Notice: what if we evaluate the model with test_z from shuffled spectrum?
# But wait: candidate count for query i might differ from query perm[i]!
# So we can group queries by candidate count or formula, OR evaluate the feature-level shuffling:
# For every query i, permute the candidate scores of spectral features randomly across candidate indices 0..counts[i]-1!
# If spectral features have no real alignment with candidates and are just decoy detectors,
# permuting them within the candidate pool or assigning random candidates will reveal it.
# Even cleaner: let's test what happens when MIST probability p is from a random spectrum!
print("Testing with candidate scores permuted within pool for all spectral features...")
z_shuf = np.array(test_z, copy=True)
# Feature 4 is structure_prior_v2 (spectrum-free). All other 14 features are spectrum-dependent.
spec_feat_indices = [idx for idx in range(P) if FEATURES[idx] != "structure_prior_v2"]

for i in range(n_test):
    cnt = test_meta["counts"][i]
    if cnt > 1:
        c_perm = rng.permutation(cnt)
        for f_idx in spec_feat_indices:
            z_shuf[f_idx, i, :cnt] = z_shuf[f_idx, i, :cnt][c_perm]

scores_shuf = np.empty((n_test, 256), dtype=np.float32)
for start in range(0, n_test, 64):
    rows = np.arange(start, min(start+64, n_test))
    with torch.no_grad():
        bx = torch.from_numpy(np.ascontiguousarray(z_shuf[:, rows].transpose(1, 2, 0)))
        bctx = torch.from_numpy(test_context[rows])
        bmask = torch.from_numpy(test_mask[rows])
        scores_shuf[rows] = model(bx, bctx, bmask).numpy()

h1_shuf, th1_shuf = eval_scores(scores_shuf, test_meta["labels"], test_mask)
print(f"Run A (Spectrum-Shuffled / Permuted Evidence): Hit@1 = {h1_shuf*100:.2f}%, Tie-Hit@1 = {th1_shuf*100:.2f}%")

print("\n--- Step 4: Run B - Pure Spectrum-Free Model ---")
# Train a model on validation using ONLY structure_prior_v2 + self_norm (no spectral features at all!)
# Load structure_prior_v2 for val and test
struct_val = np.load(RESULTS / "structure_prior_v2_full_val.scores.npz")["scores"]
struct_test = np.load(RESULTS / "structure_prior_v2_full_test.scores.npz")["scores"]

# Self-norm for val and test
# We already computed test norm_scores in test_spectrum_free_norm.py!
# Let's verify what happens if we train a logistic regression on [structure_prior_v2, -self_norm] on validation.
# Let's see: on test, structure_prior_v2 alone = 8.92% Hit@1.
# -self_norm alone = 21.87% Hit@1.
# What is the optimal combination on validation, and what does it achieve on test?
print("Fitting spectrum-free linear combiner on validation...")
