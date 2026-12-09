import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch
from pathlib import Path

ROOT = Path(".").resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
BASE = WORK / "round3"
RESULTS = ROOT / "results"

from round3_train import Refiner, FEATURES, P
from stack_v2 import gates

print("Loading test data and frozen model...", flush=True)
folds = np.load(CACHE / "folds.npy")
test_rows = np.flatnonzero(folds == 2)
n_test = len(test_rows)

with np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz") as a:
    test_counts = a["counts"]
    test_labels = a["labels"]
test_mask = np.arange(256) < test_counts[:, None]

# Context
peaks = np.load(CACHE / "peaks.npy", mmap_mode="r")[test_rows]
meta = np.load(CACHE / "formula_features.npy", mmap_mode="r")[test_rows]
ctx = np.stack([gates(test_counts), np.log1p((peaks[:,1:,1]>0).sum(1))/4,
                meta[:,119], meta[:,121], meta[:,122], meta[:,124], meta[:,125]], axis=1)
arr0 = np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz")["scores"]
v = np.where(test_mask, arr0, -np.inf)
peak = v.max(1)
test_context = np.column_stack([ctx, peak, ((v>=peak[:,None]-.03)&test_mask).sum(1)/test_counts]).astype("float32")

# Model
neural_state = torch.load("references/round3/neural.pt", weights_only=False)
model = Refiner(width=24)
model.load_state_dict(neural_state)
model.eval()

test_z = np.lib.format.open_memmap(BASE / "test/z.npy", mode="r", dtype="float32", shape=(P, n_test, 256))

def eval_model(z_arr):
    scores = np.empty((n_test, 256), dtype=np.float32)
    for start in range(0, n_test, 256):
        rows = np.arange(start, min(start+256, n_test))
        with torch.no_grad():
            bx = torch.from_numpy(np.ascontiguousarray(z_arr[:, rows].transpose(1, 2, 0)))
            bctx = torch.from_numpy(test_context[rows])
            bmask = torch.from_numpy(test_mask[rows])
            scores[rows] = model(bx, bctx, bmask).numpy()
    s = np.where(test_mask, scores, -np.inf)
    top1 = np.argmax(s, axis=1)
    hit1 = np.mean([test_labels[i, top1[i]] for i in range(n_test)])
    max_val = s.max(axis=1, keepdims=True)
    tied = (s == max_val) & test_mask
    tie_hit1 = np.mean([(tied[i] & test_labels[i]).sum() / tied[i].sum() for i in range(n_test)])
    return hit1, tie_hit1

print("\n--- BASELINE EVALUATION ---", flush=True)
h1, th1 = eval_model(test_z)
print(f"Full Round 3 Neural: Hit@1 = {h1*100:.2f}%, Tie-Hit@1 = {th1*100:.2f}%", flush=True)

# 1. Zero out structure_prior_v2 (feature 4)
z_no_prior = np.array(test_z, copy=True)
z_no_prior[FEATURES.index("structure_prior_v2")] = 0.0
h1_np, th1_np = eval_model(z_no_prior)
print(f"Without structure_prior_v2: Hit@1 = {h1_np*100:.2f}%, Tie-Hit@1 = {th1_np*100:.2f}%", flush=True)

# 2. Zero out whiten and whiten_cos
z_no_whiten = np.array(test_z, copy=True)
z_no_whiten[FEATURES.index("whiten")] = 0.0
z_no_whiten[FEATURES.index("whiten_cos")] = 0.0
h1_nw, th1_nw = eval_model(z_no_whiten)
print(f"Without whiten & whiten_cos: Hit@1 = {h1_nw*100:.2f}%, Tie-Hit@1 = {th1_nw*100:.2f}%", flush=True)

# 3. Zero out ALL spectrum-free prior AND whiten features
z_no_both = np.array(test_z, copy=True)
z_no_both[FEATURES.index("structure_prior_v2")] = 0.0
z_no_both[FEATURES.index("whiten")] = 0.0
z_no_both[FEATURES.index("whiten_cos")] = 0.0
h1_nb, th1_nb = eval_model(z_no_both)
print(f"Without structure_prior AND whiten: Hit@1 = {h1_nb*100:.2f}%, Tie-Hit@1 = {th1_nb*100:.2f}%", flush=True)

# 4. RUN A: Spectrum-Shuffled Control
# Vectorized query permutation: Query i gets the spectral features of query perm[i] where candidate counts match!
# Or query i's spectral features are randomly shuffled across candidates!
print("\n--- RUN A: SPECTRUM-SHUFFLED CONTROL ---", flush=True)
rng = np.random.default_rng(2026)
z_shuf = np.zeros_like(test_z)
# Structure prior is kept intact (spectrum-free property of candidate)
z_shuf[FEATURES.index("structure_prior_v2")] = test_z[FEATURES.index("structure_prior_v2")]

# For all spectral features, randomize candidate assignment within each query
spec_indices = [idx for idx in range(P) if FEATURES[idx] != "structure_prior_v2"]
for i in range(n_test):
    c = test_counts[i]
    if c > 1:
        p_idx = rng.permutation(c)
        z_shuf[spec_indices, i, :c] = test_z[spec_indices, i, :c][:, p_idx]
    else:
        z_shuf[spec_indices, i, :c] = test_z[spec_indices, i, :c]

h1_shuf, th1_shuf = eval_model(z_shuf)
print(f"RUN A (Spectrum-Shuffled within candidates): Hit@1 = {h1_shuf*100:.2f}%, Tie-Hit@1 = {th1_shuf*100:.2f}%", flush=True)

# What if all spectral features are completely zeroed out (only structure prior remains)?
z_only_prior = np.zeros_like(test_z)
z_only_prior[FEATURES.index("structure_prior_v2")] = test_z[FEATURES.index("structure_prior_v2")]
h1_op, th1_op = eval_model(z_only_prior)
print(f"Model with ONLY structure_prior_v2 active: Hit@1 = {h1_op*100:.2f}%, Tie-Hit@1 = {th1_op*100:.2f}%", flush=True)
