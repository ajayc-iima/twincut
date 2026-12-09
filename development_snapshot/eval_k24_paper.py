"""Test K=24 on Paper pool using frozen weight=1.0 and compare with duel4 K=12."""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import json
import numpy as np
from pathlib import Path
from round3_geometry import ROOT, WORK, CACHE, PAPER, BASE
from paper_quicksort import numpy124_argsort
from gemini_prior4 import prepare

R = ROOT / "results"

print("Running K=24 Spectral Duel on Paper pool...", flush=True)
pool = np.load(PAPER / "pool.npy")
fp = np.load(PAPER / "fp.npy", mmap_mode="r")
y = np.load(PAPER / "labels.npy")
counts = np.load(PAPER / "counts.npy")
base = np.load(BASE / "paper/primary.npy", mmap_mode="r")
p = np.load(WORK / "mist_v2_test_prob.npy", mmap_mode="r")
names = np.load(WORK / "data/compact/msg/test/part_00000/names.npy")
lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}

import csv
with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
    order = [lookup[r["identifier"]] for r in csv.DictReader(f, delimiter="\t") if r["fold"] == "test"]

# Load typicality prior
_, z_typ, _, _ = prepare("paper")
w_typ = json.loads((R / "gemini_prior4_freeze.json").read_text())["weights"]
prior = z_typ * np.where(counts < 256, *w_typ).astype("f")[:, None]

N = len(counts)
res_duel = []
res_combined = []

for i in range(N):
    n = counts[i]
    s = base[i, :n]
    top_k = min(n, 24)
    top = np.flatnonzero(s >= np.partition(s, max(0, n - top_k))[max(0, n - top_k)])
    mol = pool[i, top]
    u, inv = np.unique(fp[mol], axis=0, return_inverse=True)
    x = np.unpackbits(u, axis=1)
    active = x.max(0) != x.min(0)
    if not active.any():
        duel = np.zeros(len(top), dtype=np.float32)
    else:
        x = x[:, active].astype("f")
        pred = p[order[i], active]
        exclusive = x.sum(1)[:, None] - x @ x.T
        wx = x * pred
        evidence = (wx.sum(1)[:, None] - wx @ x.T + 1.0) / (exclusive + 2.0)
        duel = (evidence - evidence.T).mean(1)[inv]

    # Duel alone (w=1.0)
    s_duel = s.copy()
    s_duel[top] += 1.0 * duel
    idx_d = numpy124_argsort(s_duel.tolist())[::-1]
    res_duel.append([int(y[i, idx_d[:k]].any()) for k in (1, 5, 20)])

    # Combined (Duel + Typicality)
    s_comb = s_duel + prior[i, :n]
    idx_c = numpy124_argsort(s_comb.tolist())[::-1]
    res_combined.append([int(y[i, idx_c[:k]].any()) for k in (1, 5, 20)])

a_duel = np.array(res_duel)
a_comb = np.array(res_combined)

d12 = json.load(open(R / "duel4_exact.json"))
c12 = json.load(open(R / "duel4_combined.json"))

print("\n" + "=" * 70, flush=True)
print("PAPER TABLE 3 TEST RESULTS: K=24 vs K=12", flush=True)
print("=" * 70, flush=True)
print(f"Round 3 Baseline:       Hit@1 = {d12['previous'][1]*100:.2f}%, Hit@5 = {d12['previous'][2]*100:.2f}%, Hit@20 = {d12['previous'][3]*100:.2f}%")
print(f"Spectral Duel (K=12):   Hit@1 = {d12['duel'][1]*100:.2f}%, Hit@5 = {d12['duel'][2]*100:.2f}%, Hit@20 = {d12['duel'][3]*100:.2f}% (+{d12['extra_correct']} hits)")
print(f"Spectral Duel (K=24):   Hit@1 = {a_duel[:,0].mean()*100:.2f}%, Hit@5 = {a_duel[:,1].mean()*100:.2f}%, Hit@20 = {a_duel[:,2].mean()*100:.2f}% (+{int((a_duel[:,0] - np.array([res[0] for res in res_duel])).sum())} extra)")
print(f"Combined (K=12 + Typ):  Hit@1 = {c12['duel'][1]*100:.2f}%, Hit@5 = {c12['duel'][2]*100:.2f}%, Hit@20 = {c12['duel'][3]*100:.2f}% (+{c12['extra_correct']} hits)")
print(f"Combined (K=24 + Typ):  Hit@1 = {a_comb[:,0].mean()*100:.2f}%, Hit@5 = {a_comb[:,1].mean()*100:.2f}%, Hit@20 = {a_comb[:,2].mean()*100:.2f}%")
