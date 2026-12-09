import os
import json
import numpy as np
import torch
from pathlib import Path

# Load test set features and model
ROOT = Path(".").resolve()
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
BASE = WORK / "round3"
RESULTS = ROOT / "results"

with np.load(RESULTS / "mist_v2_cosine_full_test.scores.npz") as a:
    b = {k: a[k] for k in ("rows", "counts", "labels", "query_ids")}

n = len(b["rows"])
mask = np.arange(256) < b["counts"][:, None]

# Load frozen neural model
from round3_train import Refiner, batch, FEATURES, P

model_state = torch.load("references/round3/neural.pt", weights_only=False)
model = Refiner(width=24)
model.load_state_dict(model_state)
model.eval()

# Load the z-scored test features (P, n, 256)
z_path = BASE / "test/z.npy"
z = np.lib.format.open_memmap(z_path, mode="r", dtype="float32", shape=(P, n, 256))

# First, verify baseline un-shuffled accuracy
scores_orig = np.empty((n, 256), dtype=np.float32)
for start in range(0, n, 64):
    rows = np.arange(start, min(start+64, n))
    with torch.no_grad():
        bx = torch.from_numpy(np.ascontiguousarray(z[:, rows].transpose(1, 2, 0)))
        bctx = torch.from_numpy(b["context"][rows])
        bmask = torch.from_numpy(b["mask"][rows])
        scores_orig[rows] = model(bx, bctx, bmask).numpy()

top1_orig = np.argmax(np.where(mask, scores_orig, -np.inf), axis=1)
hit1_orig = np.mean([b["labels"][i, top1_orig[i]] for i in range(n)])
print(f"Original Unshuffled Model Hit@1: {hit1_orig*100:.2f}%")

# Now: Ablation A - Spectrum-shuffled control
# We shuffle the spectrum index: query i receives the spectral features of query perm[i]
# But candidate mask and candidate pool remain intact!
rng = np.random.default_rng(42)
perm = rng.permutation(n)
# Make sure no query matches itself
for i in range(n):
    if perm[i] == i:
        swap = (i + 1) % n
        perm[i], perm[swap] = perm[swap], perm[i]

scores_shuffled = np.empty((n, 256), dtype=np.float32)
for start in range(0, n, 64):
    rows = np.arange(start, min(start+64, n))
    shuf_rows = perm[rows]
    # bx uses spectral features from shuf_rows, but candidate dimension from rows?
    # Wait! If candidate pools have different sizes, z is normalized per-candidate.
    # What if we shuffle the query context and all spectrum-dependent feature rows?
    # In z: shape is (P, n, 256). The candidates are at index :counts[i].
    # Let's test shuffling queries directly:
    # Query i's candidates are scored against perm[i]'s spectrum.
