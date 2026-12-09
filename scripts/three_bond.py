"""One-seed test of three-cut fragments on validation (plan: results/validation_extensions_plan.json). Linux, GPU.

  python scripts/three_bond.py --cells val_top32_cells.npz --work <local dir> --out <dir>
  python scripts/three_bond.py --smoke ...      # a few steps and cells, any device

A three-cut token is a connected piece bounded by exactly three cuttable bonds (acyclic single bonds or ring bonds).
Kind = 30 + route x 20 + mass band x 4 + shift, route = no, two or three ring bonds among the cuts, shift -3/-1/+1/+3 H.
The tokens join the two-cut tokens in one mass-sorted library with six atoms per token (retained, lost) x 3; two-cut
tokens leave the third pair empty. Training follows twoexpert/train.py. The released two-cut model is scored on the
same cells as a parity check and on the MIST-only lists for scripts/validation_extensions.py.
"""
import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import model as M, paths  # noqa: E402
from twoexpert import train as TR  # noqa: E402
from twoexpert.data import Split  # noqa: E402
from twoexpert.library import CODE_MASS, H_MASS, BondLibrary, two_bond_tokens  # noqa: E402
from twoexpert.matching import match_tables  # noqa: E402
from twoexpert.panels import training_panels  # noqa: E402

KINDS3 = 60
NONE = 65535
THREE_BOND_INIT = -4.


def _numba_three():
    from numba import njit

    @njit
    def enumerate3(elem, nh, bu, bv, single, inring, hm, code_mass, out_m, out_k, out_a):
        n, nb = len(elem), len(bu)
        am = np.empty(n)
        for a in range(n):
            if elem[a] < 1 or elem[a] > 11:
                return 0
            am[a] = code_mass[elem[a]] + nh[a] * hm
        total = am.sum()
        start = np.zeros(n + 1, np.int64)
        for e in range(nb):
            start[bu[e] + 1] += 1
            start[bv[e] + 1] += 1
        start = np.cumsum(start)
        pos = start[:-1].copy()
        nbr, eid = np.empty(2 * nb, np.int64), np.empty(2 * nb, np.int64)
        for e in range(nb):
            for x, z in ((bu[e], bv[e]), (bv[e], bu[e])):
                nbr[pos[x]], eid[pos[x]] = z, e
                pos[x] += 1
        cut = inring | single
        tin, tout, low, up = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
        sub, ptr, stack = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
        order = np.empty(n, np.int64)
        k = 0
        for e1 in range(nb):
            if not cut[e1]:
                continue
            for e2 in range(e1 + 1, nb):
                if not cut[e2]:
                    continue
                tin[:] = -1
                clock = 0
                for root in (bu[e1], bv[e1]):
                    if tin[root] >= 0:
                        continue
                    first = clock                       # depth-first search of root's component without e1, e2
                    tin[root] = low[root] = clock
                    order[clock] = root
                    clock += 1
                    up[root], sub[root], ptr[root] = -1, am[root], start[root]
                    stack[0], depth = root, 1
                    while depth:
                        a = stack[depth - 1]
                        if ptr[a] < start[a + 1]:
                            z, e = nbr[ptr[a]], eid[ptr[a]]
                            ptr[a] += 1
                            if e == e1 or e == e2 or e == up[a]:
                                continue
                            if tin[z] >= 0:
                                low[a] = min(low[a], tin[z])
                            else:
                                tin[z] = low[z] = clock
                                order[clock] = z
                                clock += 1
                                up[z], sub[z], ptr[z] = e, am[z], start[z]
                                stack[depth] = z
                                depth += 1
                        else:
                            tout[a] = clock
                            depth -= 1
                            if depth:
                                p = stack[depth - 1]
                                low[p] = min(low[p], low[a])
                                sub[p] += sub[a]
                    for i in range(first + 1, clock):
                        c = order[i]
                        e3 = up[c]
                        if e3 <= e2 or not cut[e3] or low[c] < tin[c]:
                            continue                    # e3 must be a bridge of what is left
                        for side in range(2):
                            r = np.empty(6, np.int64)
                            ok = True
                            for q in range(3):
                                e = (e1, e2, e3)[q]
                                u, v = bu[e], bv[e]
                                iu = tin[c] <= tin[u] < tout[c]
                                iv = tin[c] <= tin[v] < tout[c]
                                if side:
                                    iu = first <= tin[u] < clock and not iu
                                    iv = first <= tin[v] < clock and not iv
                                if iu == iv:
                                    ok = False
                                    break
                                r[2 * q], r[2 * q + 1] = (u, v) if iu else (v, u)
                            if not ok:
                                continue
                            m = sub[root] - sub[c] if side else sub[c]
                            rings = int(inring[e1]) + int(inring[e2]) + int(inring[e3])
                            route = 0 if rings == 0 else rings - 1
                            band = min(4, max(0, int(5 * m / total)))
                            for sh in range(4):
                                v = m + (2 * sh - 3) * hm
                                if v <= 5 or v >= total - 1:
                                    continue
                                if k >= len(out_m):
                                    return -1
                                out_m[k], out_k[k] = v, 30 + route * 20 + band * 4 + sh
                                out_a[k] = r
                                k += 1
        return k

    return enumerate3


def three_bond_tokens(lib, i, cap=100000, _fn=[]):
    if not _fn:
        _fn.append(_numba_three())
    atom = np.asarray(lib.atom[lib.atom_off[i]:lib.atom_off[i + 1]])
    sl = slice(lib.edge_off[i], lib.edge_off[i + 1])
    edge, bond = np.asarray(lib.edge[sl]).astype(np.int64), np.asarray(lib.bond[sl])
    keep = edge[:, 0] < edge[:, 1]
    while True:
        m, k, a = np.empty(cap), np.empty(cap, np.uint8), np.empty((cap, 6), np.int64)
        n = _fn[0](atom[:, 0].astype(np.int64), atom[:, 4].astype(np.float64), edge[keep, 0], edge[keep, 1],
                   bond[keep, 0] == 0, bond[keep, 1] == 1, H_MASS, CODE_MASS, m, k, a)
        if n >= 0:
            return m[:n], k[:n], a[:n]
        cap *= 4


class Tokens:
    """In-memory counterpart of twoexpert.library.PairLibrary."""

    def __init__(self, off, mass, kind, atoms):
        self.off, self.mass, self.kind, self.atoms = off, mass, kind, atoms


def _chunk(job):
    lib, idx, three, path = _G["lib"], job[0], job[1], job[2]
    parts, counts = [], []
    for i in idx:
        m, k, a = two_bond_tokens(lib, int(i))
        if three:
            m3, k3, a3 = three_bond_tokens(lib, int(i))
            a = np.concatenate([np.c_[a, np.full((len(a), 2), NONE)], a3])
            m, k = np.r_[m, m3], np.r_[k, k3]
            o = np.argsort(m, kind="stable")
            m, k, a = m[o], k[o], a[o]
        parts.append((m.astype("f4"), k.astype("u1"), a.astype("u2")))
        counts.append(len(m))
    np.savez(path, **{n: np.concatenate([p[j] for p in parts]) for j, n in enumerate("mka")})
    return counts


_G = {}


def build_tokens(lib, molecules, three, work, workers):
    t = time.time()
    _G["lib"] = lib
    mols = np.unique(molecules)
    groups = np.array_split(mols, max(1, len(mols) // 1000))
    jobs = [(g, three, str(work / f"tokens_{i}.npz")) for i, g in enumerate(groups)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            counts = pool.map(_chunk, jobs, chunksize=1)
    else:
        counts = [_chunk(j) for j in jobs]
    n = np.zeros(len(lib.ids), np.int64)
    n[mols] = np.concatenate(counts)
    total, width = int(n.sum()), 6 if three else 4
    out = Tokens(np.r_[0, np.cumsum(n)], np.empty(total, "f4"), np.empty(total, "u1"), np.empty((total, width), "u2"))
    p = 0
    for j in jobs:
        with np.load(j[2]) as z:
            q = p + len(z["m"])
            out.mass[p:q], out.kind[p:q], out.atoms[p:q] = z["m"], z["k"], z["a"]
        p = q
        os.remove(j[2])
    print(f"{len(mols)} molecules, {total} multi-cut tokens, {time.time() - t:.0f} s", flush=True)
    return out


def three_bond_model(rt, init, device):
    """The two-cut architecture with 90 multi-cut kinds and up to three (retained, lost) atom pairs per token."""
    import torch
    from torch import nn
    old, M.KINDS2 = M.KINDS2, M.KINDS2 + KINDS3
    torch.manual_seed(1051)
    model = M.build(rt["logbase_1051"], rt["bglogit_1051"], True)
    M.KINDS2 = old
    with torch.no_grad():
        model.logbase2[:, old:] += THREE_BOND_INIT - M.TWO_BOND_INIT

    def pair_basis(x, a, kind):
        x = torch.cat([x, x.new_zeros(1, x.shape[1])])
        a = torch.where(a >= NONE, len(x) - 1, a)
        return model.hyp2(torch.cat([x[a[:, 0]] + x[a[:, 2]] + x[a[:, 4]], x[a[:, 1]] + x[a[:, 3]] + x[a[:, 5]],
                                     model.kind2(kind.long())], 1))
    model.pair_basis = pair_basis
    missing, unexpected = model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True), strict=False)
    assert not unexpected and {k.split(".")[0] for k in missing} == {"kind2", "hyp2", "v", "v2", "logbase2"}
    return model.to(device)


class Batches:
    """Dataset of graph/match tensors; batches = list of (spectrum indices, molecule indices). Workers return offsets and
    matches only. The long multi-cut token lists stay on the device and are expanded there (on_device)."""

    def __init__(self, batches, conditions, obs, lib, tokens, device):
        import torch
        self.batches, self.c, self.obs, self.lib, self.tok = batches, conditions.astype(np.int64), obs, lib, tokens
        one = dict(key=0, weight=obs[3].astype("f4"), c=self.c)
        self.shared = M.Batcher(one, lib)
        self.precursor, self.sigma, self.device = obs[0].astype("f4"), obs[2].astype("f4"), device
        self.weight, self.cond = self.shared.weight.to(device), self.shared.c.to(device)
        self.atoms = torch.from_numpy(tokens.atoms.view("i2")).to(device)      # u2 bits; restored in on_device
        self.kind = torch.from_numpy(tokens.kind).to(device)

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        import torch
        torch.set_num_threads(1)
        T = torch.from_numpy
        spec, mol = (np.asarray(x, np.int64) for x in self.batches[i])
        b = match_tables(spec, mol, self.c, self.obs, self.lib.hyp, self.lib.mass)
        t = match_tables(spec, mol, self.c, self.obs, self.tok.off, self.tok.mass, store="dz")
        b.update(spec=spec, mol=mol)
        self.shared.b = b
        g, w = self.shared.tensors(np.arange(len(spec)))
        mols, inv = np.unique(mol, return_inverse=True)
        pair, branch = w["pb_pair"].numpy(), w["pb_branch"].numpy()
        count = self.tok.off[mols + 1] - self.tok.off[mols]
        start = np.r_[0, np.cumsum(count)][:-1][inv][pair]
        n = np.diff(t["match_off"]).reshape(-1, 2)[pair, branch]       # branch rows follow the flat match order
        m_pb = np.repeat(np.arange(len(pair)), n)
        r = spec[pair][m_pb]
        width = self.precursor[r].astype(np.float64) - 1.5
        logscale = np.log(width * .39894228 / self.sigma[r, t["mj"]]).astype(np.float32)
        w.update(pm_pb=T(m_pb), pm_h=T(t["ma"].astype(np.int64) + start[m_pb]), pm_j=T(t["mj"].astype(np.int64)),
                 pm_logk=T(logscale) - .5 * T(np.abs(t["mk"])) ** 2)
        natom = self.lib.atom_off[mols + 1] - self.lib.atom_off[mols]
        x = dict(first=T(self.tok.off[mols]), count=T(count), abase=T(np.r_[0, np.cumsum(natom)][:-1]), start=T(start),
                 lim=T(t["lim"][pair, branch]))
        return i, g, w, x

    def on_device(self, g, w, x):
        import torch
        g, w, x = (to(d, self.device) for d in (g, w, x))

        def ranges(first, count):
            owner = torch.repeat_interleave(torch.arange(len(count), device=count.device), count)
            return owner, torch.arange(len(owner), device=count.device) - (count.cumsum(0) - count)[owner] + first[owner]
        owner, q = ranges(x["first"], x["count"])
        a = self.atoms[q].long() & 0xFFFF
        g["patoms"], g["pkind"] = a + x["abase"][owner][:, None], self.kind[q]
        w["pwin_pb"], w["pwin_h"] = ranges(x["start"], x["lim"])
        return g, w

    def loader(self, workers):
        import torch
        self[0]                                          # compile the kernels before the workers fork
        extra = dict(prefetch_factor=3, multiprocessing_context="fork") if workers else {}
        return torch.utils.data.DataLoader(self, batch_size=None, shuffle=False, num_workers=workers, **extra)


def to(d, device):
    return {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in d.items()}


def train_batches(panels, seed=1051):
    """The (spectrum, candidates) draws of twoexpert.train.train, in order."""
    out, lens = [], []
    steps = math.ceil(len(panels) / TR.BATCH)
    for epoch in range(TR.EPOCHS):
        rng = np.random.default_rng([seed, epoch])
        sequence = rng.permutation(len(panels))
        pick = rng.random((len(panels), 1))
        for bidx in np.array_split(sequence, steps):
            spec, cand = [], []
            for b in bidx:
                s, target, neg = panels[b]
                if len(neg) > TR.NEGATIVES:
                    neg = neg[np.random.default_rng([seed, epoch, int(b)]).permutation(len(neg))[:TR.NEGATIVES]]
                cand.append(np.r_[target, neg].astype(np.int64))
                spec.append(np.full(len(cand[-1]), s[int(pick[b, 0] * len(s))]))
            out.append((np.concatenate(spec), np.concatenate(cand)))
            lens.append([len(c) for c in cand])
    return out, lens, steps


def fit(model, data, lens, steps, device, workers, max_steps, epoch_limit):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=TR.LR, weight_decay=1e-4)
    total = TR.EPOCHS * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 200) * .5 * (1 + math.cos(math.pi * s / total)))
    t, running = time.time(), 0.
    for i, *parts in data.loader(workers):
        raw = M.pair_scores(model, *data.on_device(*parts), data.weight, data.cond)
        rr = torch.split(raw, lens[i])
        logits = torch.nn.utils.rnn.pad_sequence(rr, batch_first=True, padding_value=-torch.inf) / TR.TAU
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(rr), dtype=torch.long, device=device)) \
            - TR.LAMBDA * torch.stack([r[0] for r in rr]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        sched.step()
        running += loss.item()
        if (i + 1) % steps == 0 or i + 1 == max_steps:
            print(f"epoch {(i + 1) / steps:.2f} loss {running / ((i % steps) + 1):.5f} ({time.time() - t:.0f} s)", flush=True)
            running = 0.
            if i + 1 == steps and time.time() - t > epoch_limit:
                sys.exit("one epoch is over the time limit; stopping to protect the GPU budget")
        if i + 1 == max_steps:
            break
    return model.eval()


def score(model, cells, split, obs, lib, tokens, device, workers, budget=1_500_000):
    """Scores of the True cells. Batches group equal molecules and stay under a token budget."""
    import torch
    t = time.time()
    spec, col = np.nonzero(cells)
    mol = lib.index(split.pool[spec, col])
    o = np.argsort(mol, kind="stable")
    spec, col, mol = spec[o], col[o], mol[o]
    size = (tokens.off[mol + 1] - tokens.off[mol]) * np.where(split.sodium[spec], 2, 1)
    cuts, run = [0], 0
    for i, s in enumerate(size.tolist()):
        if i > cuts[-1] and (run + s > budget or i - cuts[-1] == 512):
            cuts.append(i)
            run = 0
        run += s
    cuts.append(len(spec))
    data = Batches([(spec[a:b], mol[a:b]) for a, b in zip(cuts, cuts[1:])], split.conditions, obs, lib, tokens, device)
    out = np.full(cells.shape, -np.inf, np.float32)
    with torch.no_grad():
        for i, *parts in data.loader(workers):
            sl = slice(cuts[i], cuts[i + 1])
            out[spec[sl], col[sl]] = M.pair_scores(model, *data.on_device(*parts), data.weight, data.cond).float().cpu().numpy()
    print(f"scored {len(spec)} cells in {len(cuts) - 1} batches, {time.time() - t:.0f} s", flush=True)
    return out


def keep(a, name):
    """Copy a finished file from local disk to --out (large writes to the shared filesystem can fail)."""
    a.out.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            return (a.out / name).write_bytes((a.work / name).read_bytes())
        except OSError as e:
            print("copy retry", name, e, flush=True)
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--epoch-limit", type=float, default=45)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.work.mkdir(parents=True, exist_ok=True)
    rt = np.load(paths.MODELS / "rate_table.npz")
    with np.load(a.cells) as z:
        A, B = z["A"], z["B"]
    if a.smoke:
        A[60:], B[60:] = False, False
    val, vlib = Split("val"), BondLibrary(paths.data() / "libraries/val/bonds")
    obs = val.observations()
    with np.load(paths.data() / "scores/val.npz") as z:
        stored = z["forward2_cv"]

    two = M.load(paths.MODELS / "forward_two_bond_seed1051.pt", rt, 1051, True).to(device)
    cells = (A & ~np.isfinite(stored)) | (B & (np.arange(len(B)) % 50 == 0)[:, None])
    f2 = score(two, cells, val, obs, vlib, build_tokens(vlib, vlib.index(val.pool[cells]), False, a.work, a.workers), device, a.workers)
    both = np.isfinite(f2) & np.isfinite(stored)
    print("two-cut parity with stored scores:", int(both.sum()), "cells, max abs difference", np.abs(f2 - stored)[both].max(), flush=True)
    np.savez_compressed(a.work / "two_bond_listA.npz", scores=np.where(A & ~both, f2, -np.inf).astype("f4"))
    keep(a, "two_bond_listA.npz")

    tr, tlib = Split("train"), BondLibrary(paths.data() / "libraries/train/bonds")
    batches, lens, steps = train_batches(training_panels(tr, tlib))
    if a.smoke:
        batches, lens = batches[:8], lens[:8]
    tokens = build_tokens(tlib, np.concatenate([m for _, m in batches]), True, a.work, a.workers)
    data = Batches(batches, tr.conditions, tr.observations(), tlib, tokens, device)
    model = three_bond_model(rt, paths.MODELS / "forward_single_bond_seed1051.pt", device)
    fit(model, data, lens, steps, device, a.workers, 8 if a.smoke else 0, a.epoch_limit)
    torch.save(model.state_dict(), a.work / "forward_three_bond_seed1051.pt")
    keep(a, "forward_three_bond_seed1051.pt")
    del data, tokens
    torch.cuda.empty_cache()
    tokens = build_tokens(vlib, vlib.index(val.pool[B]), True, a.work, a.workers)
    np.savez_compressed(a.work / "three_bond_listB.npz", scores=score(model, B, val, obs, vlib, tokens, device, a.workers))
    keep(a, "three_bond_listB.npz")
    print("done", flush=True)


if __name__ == "__main__":
    main()
