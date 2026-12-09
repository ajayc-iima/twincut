"""Predict measured fragmentation patterns from molecular fingerprints and acquisition conditions."""
import argparse
import os
from pathlib import Path

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "2"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
PAPER = WORK / "paper_table3"
OUT = WORK / "response8"
CHECKPOINT = ROOT / "references/ion_response8.pt"
VOCAB = 384
MAXBIN = 50002
SEED = 819


def cache(name):
    return np.load(CACHE / (name + ".npy"), mmap_mode="r")


def conditions(rows):
    meta = cache("formula_features")[rows, 121:]
    energy = np.where(meta[:, 4] > 0, 1 + np.digitize(meta[:, 3], [.16, .31, .51]), 0)
    return (meta[:, 0].astype(int) * 10 + meta[:, 1].astype(int) * 5 + energy).astype("int64")


def events(peaks):
    mz = peaks[:, 1:, 0]
    loss = peaks[:, :1, 0] - mz
    valid = (loss > 1.5) & (peaks[:, 1:, 1] > 0)
    intensity = np.sqrt(peaks[:, 1:, 1]) * valid
    idx = np.argsort(-intensity, axis=1, kind="stable")[:, :8]
    top = np.take_along_axis(mz, idx, axis=1)
    weight = np.take_along_axis(intensity, idx, axis=1)
    left, right = np.triu_indices(8, 1)
    delta = abs(top[:, left] - top[:, right])
    pair_weight = weight[:, left] * weight[:, right] * (delta > 1.5)
    for masses, weights in ((mz, intensity), (loss, intensity), (delta, pair_weight)):
        bins = np.rint(masses * 50).clip(0, MAXBIN - 1).astype(np.int32)
        yield bins, weights


def make_vocab(rows):
    totals = np.zeros((3, MAXBIN), dtype=np.float64)
    peaks = cache("peaks")
    for i in range(0, len(rows), 768):
        for head, (bins, weights) in enumerate(events(peaks[rows[i:i + 768]])):
            # Each acquisition contributes at most one count per occupied peak/pair.
            totals[head] += np.bincount(bins.ravel(), weights=(weights > 0).ravel(), minlength=MAXBIN)
    lookup = np.full((3, MAXBIN), -1, np.int32)
    for head in range(3):
        chosen = np.argsort(-totals[head], kind="stable")[:VOCAB]
        lookup[head, chosen] = np.arange(VOCAB)
    return lookup


def histogram(peaks, lookup):
    result = np.zeros((len(peaks), 3, VOCAB), np.float32)
    for head, (bins, weights) in enumerate(events(peaks)):
        token = lookup[head, bins]
        row, col = np.where((token >= 0) & (weights > 0))
        np.add.at(result[:, head], (row, token[row, col]), weights[row, col])
    result /= result.sum(2, keepdims=True).clip(1e-8)
    return result


def folded(packed):
    b = np.unpackbits(packed, axis=1).reshape(len(packed), 2, 2048)
    return torch.from_numpy((b[:, 0] | b[:, 1]).astype(np.float32))


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2048, 144), nn.LayerNorm(144), nn.GELU(),
                                     nn.Dropout(.14), nn.Linear(144, 96), nn.LayerNorm(96))
        self.conditions = nn.Embedding(20, 192)
        self.fragments = nn.Linear(96, 3 * VOCAB)
        self.adduct = nn.Linear(96, 1)
        nn.init.zeros_(self.conditions.weight)

    def forward(self, bits, condition):
        h = self.encoder(bits)
        scale, shift = self.conditions(condition).chunk(2, dim=1)
        conditional = F.gelu(h * (1 + scale) + shift)
        logp = F.log_softmax(self.fragments(conditional).reshape(-1, 3, VOCAB), dim=2)
        return logp, self.adduct(h).flatten()


def fit():
    rows = np.flatnonzero(cache("folds") == 0)
    molecules = cache("query_molecule_indices")[cache("query_ids")[rows]]
    codes = conditions(rows)
    groups, reverse = np.unique(np.column_stack((molecules, codes)), axis=0, return_inverse=True)
    lookup = make_vocab(rows)
    counts = np.bincount(reverse)
    target = np.zeros((len(groups), 3, VOCAB), np.float32)
    peaks = cache("peaks")
    for start in range(0, len(rows), 384):
        sl = slice(start, start + 384)
        np.add.at(target, reverse[sl], histogram(peaks[rows[sl]], lookup))
    target /= counts[:, None, None]
    # For the ionization head each molecule contributes equally, including molecules
    # observed under both adducts. Fragmentation targets average repeated acquisitions.
    distinct, mol_index = np.unique(groups[:, 0], return_inverse=True)
    sodium_count = np.bincount(mol_index, weights=(groups[:, 1] >= 10) * counts)
    adduct_rate = sodium_count / np.bincount(mol_index, weights=counts)
    repeat_weight = torch.tensor(1 / np.bincount(mol_index)[mol_index], dtype=torch.float32)
    packed = cache("fingerprints_packed")[distinct]
    target = torch.from_numpy(target)
    adduct_rate = torch.from_numpy(adduct_rate[mol_index].astype(np.float32))
    c = torch.from_numpy(groups[:, 1])
    torch.manual_seed(SEED)
    model = Response()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    for epoch in range(13):
        if epoch == 9:
            for group in opt.param_groups:
                group["lr"] = .0005
        order = torch.randperm(len(groups))
        loss_sum = 0.
        for batch in order.split(256):
            logp, logit = model(folded(packed[mol_index[batch.numpy()]]), c[batch])
            ce = -(logp * target[batch]).sum(2).sum(1)
            adduct = F.binary_cross_entropy_with_logits(logit, adduct_rate[batch], reduction="none")
            loss = ce.mean() + .6 * (adduct * repeat_weight[batch]).sum() / repeat_weight[batch].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(batch)
        print("epoch", epoch + 1, "loss", round(loss_sum / len(groups), 4), flush=True)
    torch.save(dict(model=model.state_dict(), lookup=torch.from_numpy(lookup), groups=len(groups),
                    spectra=len(rows), molecules=len(distinct), seed=SEED), CHECKPOINT)


@torch.inference_mode()
def score(split):
    state = torch.load(CHECKPOINT, weights_only=True)
    model = Response()
    model.load_state_dict(state["model"])
    model.eval()
    rows = np.flatnonzero(cache("folds") == (1 if split == "val" else 2))
    if split == "val":
        q = cache("query_ids")[rows]
        offsets = cache("candidate_offsets")
        counts = offsets[q + 1] - offsets[q]
        valid = np.arange(256) < counts[:, None]
        pool = cache("candidate_indices")[np.where(valid, offsets[q, None] + np.arange(256), 0)]
        packed = cache("fingerprints_packed")
    else:
        pool = np.load(PAPER / "pool.npy", mmap_mode="r")
        valid = pool >= 0
        packed = np.load(PAPER / "fp.npy", mmap_mode="r")
    context = conditions(rows)
    peaks = cache("peaks")
    dest = OUT / split
    dest.mkdir(exist_ok=True, parents=True)
    names = ("ions", "losses", "spacing", "adduct")
    outputs = [np.full(pool.shape, -np.inf, dtype=np.float32) for _ in names]
    # Reuse candidate predictions between replicate rows with matching acquisition conditions.
    groups = {}
    for i, c in enumerate(context):
        groups.setdefault((pool[i, valid[i]].tobytes(), int(c)), []).append(i)
    lookup = state["lookup"].numpy()
    for (raw, code), indices in groups.items():
        mols = np.frombuffer(raw, dtype=pool.dtype)
        logp, logit = model(folded(packed[mols]), torch.full((len(mols),), code))
        h = histogram(peaks[rows[indices]], lookup)
        for j in range(3):
            outputs[j][indices, :len(mols)] = h[:, j] @ logp[:, j].numpy().T
        outputs[3][indices, :len(mols)] = F.logsigmoid(logit if code >= 10 else -logit).numpy()
    for name, arr in zip(names, outputs):
        assert np.array_equal(np.isfinite(arr), valid)
        np.save(dest / (name + ".npy"), arr)
    print("scored", split, len(groups), "candidate lists with acquisition conditions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "val", "paper"])
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.stage == "train":
        fit()
    else:
        score(args.stage)
