"""Compare finalists after all the frozen spectral and library evidence is available."""
import argparse
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import torch
from scipy.special import logit, logsumexp
from torch import nn
from discord8 import bit_evidence
from likelihood8 import load_data
from round8_evaluate import CACHE, FREEZE, RESULTS, ROOT, WORK, channel, digest, load, tied

OUT = WORK / "finalist9"
MODEL = ROOT / "references/finalist9.pt"
K = 16
PAIR_DIM = 20
NODE_NAMES = ("round4", "tournament", "response", "adduct", "topology", "fragment_contrast", "neighborhood")


def incumbent(split):
    scores = np.load(WORK / "round6" / split / "round4.npy")
    valid = np.isfinite(scores)
    frozen = json.loads(FREEZE.read_text())
    parts = {"round4": scores.copy()}
    for name, w in frozen["choices"].items():
        if w:
            parts[name] = channel(name, split, valid, frozen["floors"])
            scores += w * parts[name]
    return scores, parts


def prepare(split):
    folder = OUT / split
    folder.mkdir(exist_ok=True, parents=True)
    scores, parts = incumbent(split)
    packed, blocks, _, pred, order, _ = load_data(split)
    with np.load(WORK/"views8"/split/"null.npz") as f:
        null, null_idx = f["p"], f["index"]
    with np.load(WORK/"round3/bitcal3/coefficients.npz") as f:
        prior, rel = f["prior"], f["weight"]
    rows = np.flatnonzero(np.load(CACHE/"folds.npy") == (1 if split == "val" else 2))
    peak = np.load(CACHE/"peaks.npy", mmap_mode="r")[rows]
    numpeak = ((peak[:,1:,1] > 0) & (peak[:,1:,0] < peak[:,:1,0] - 1.5)).sum(1)
    meta = np.load(CACHE/"formula_features.npy", mmap_mode="r")[rows]
    counts = np.isfinite(scores).sum(1)
    context = np.column_stack([np.log1p(numpeak)/4, np.log1p(counts)/5, meta[:,121],
                               meta[:,119], meta[:,122], meta[:,124].clip(0,1.5), meta[:,125]])
    cols = np.full((len(rows),K), -1, np.int16)
    pair = np.lib.format.open_memmap(folder/"pair.npy","w+",np.float16,(len(rows),K,K,PAIR_DIM))
    for indices, molecules in blocks:
        for i in indices:
            s = scores[i,:len(molecules)]
            cutoff = np.partition(s, max(0,len(s)-K))[max(0,len(s)-K)]
            chosen = np.flatnonzero(s >= cutoff)
            if len(chosen) > K:
                chosen = np.flatnonzero(s > cutoff)
            n = len(chosen)
            cols[i,:n] = chosen
            if n < 2:
                continue
            packed_bits = packed[molecules[chosen]]
            active = np.unpackbits(np.bitwise_or.reduce(packed_bits,axis=0)).astype(bool)
            bits = np.unpackbits(packed_bits,axis=1)[:,active].astype("f")
            p = pred[order[i], active]
            q = null[null_idx[i], active]
            existing = bit_evidence(bits,p,prior[active],rel[active])
            log_gain = (logit(p.clip(1e-6,1-1e-6)) - logit(q.clip(1e-6,1-1e-6))).clip(-8,8)
            signal = np.stack([p-q,np.maximum(p-q,0),np.tanh(log_gain/3), (log_gain > 1).astype("f")])
            weighted = bits[None,:,:] * signal[:,None,:]
            count = bits.sum(1)[:,None] - bits@bits.T
            exclusive = (weighted.sum(2)[:,:,None] - weighted@bits.T) / (1 + count)
            pair[i,:n,:n] = np.concatenate((existing,exclusive.transpose(1,2,0)), axis=2)
    pair.flush()
    valid = cols >= 0
    node = []
    for name in NODE_NAMES:
        a = np.take_along_axis(parts[name],cols.clip(0),axis=1)
        a = np.where(valid,a,0.)
        center = a.sum(1,keepdims=True)/valid.sum(1,keepdims=True).clip(1)
        node.append(np.where(valid,(a-center).clip(-8,8),0))
    top = np.where(valid,np.take_along_axis(scores,cols.clip(0),axis=1),-1e4)
    other = scores.copy()
    r,c = np.where(valid)
    other[r,cols[r,c]] = -np.inf
    np.savez(folder/"queries.npz", cols=cols, top=top, node=np.stack(node,-1).astype("f"),
             context=context.astype("f"), other=logsumexp(other,axis=1).clip(-1e4))
    np.save(folder/"incumbent.npy", scores)
    print("Prepared",split,len(scores),"spectra",flush=True)


class Finalists(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2*PAIR_DIM,48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48,24))
        self.node = nn.Linear(len(NODE_NAMES),24)
        self.context = nn.Linear(7,24)
        self.output = nn.Sequential(nn.GELU(),nn.Linear(24,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, pair, node, context, score, valid):
        h = self.pair(torch.cat((pair, pair.transpose(1,2)), -1))
        nodes = self.node(node)
        h = h + nodes[:,:,None] - nodes[:,None,:] + self.context(context)[:,None,None]
        votes = self.output(h).squeeze(-1)
        rivals = torch.softmax(score.masked_fill(~valid,-1e4) / 1.5, dim=1)
        difference = ((votes-votes.transpose(1,2)) @ rivals.unsqueeze(-1)).squeeze(-1)
        return (3.5 * torch.tanh(difference/3.5)).masked_fill(~valid,0)


class Dataset:
    def __init__(self, split):
        path = OUT / split
        self.pair = np.load(path/"pair.npy",mmap_mode="r")
        with np.load(path/"queries.npz") as f:
            self.cols = f["cols"]
            self.valid = self.cols >= 0
            self.inputs = [torch.from_numpy(x) for x in (f["node"],f["context"],f["top"],self.valid)]
            self.other = torch.from_numpy(f["other"])
        if split == "val":
            _,self.y,_,self.keys = load("val")
            target = self.cols == self.y.argmax(1)[:,None]
            self.target = torch.from_numpy(np.where(target.any(1),target.argmax(1),K))

    def batch(self, ix):
        return torch.from_numpy(np.array(self.pair[ix],dtype="f")), *(v[ix] for v in self.inputs)

    def expand(self, deltas):
        out = np.zeros((len(self.cols),256), dtype="f")
        row,col = np.where(self.valid)
        out[row,self.cols[row,col]] = deltas[row,col]
        return out


def train(dataset, indices):
    torch.manual_seed(923)
    rng = np.random.default_rng(923)
    model = Finalists()
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    groups = {}
    for i in indices:
        groups.setdefault(dataset.keys[i], []).append(i)
    for epoch in range(9):
        selected = np.concatenate([rng.choice(g,min(len(g),5),replace=False) for g in groups.values()])
        rng.shuffle(selected)
        for start in range(0,len(selected),80):
            ix = selected[start:start+80]
            batch = dataset.batch(ix)
            delta = model(*batch)
            logits = torch.cat([batch[-2]+delta,dataset.other[ix,None]],dim=1)
            loss = nn.functional.cross_entropy(logits,dataset.target[ix]) + .035*delta.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model, dataset, ix):
    return np.concatenate([model(*dataset.batch(ix[j:j+96])).numpy() for j in range(0,len(ix),96)])


def fit():
    d = Dataset("val")
    keys = np.random.default_rng(337).permutation(np.unique(d.keys))
    delta = np.zeros(d.valid.shape,dtype="f")
    base = np.load(OUT/"val/incumbent.npy", mmap_mode="r")
    assert abs(tied(base,d.y).mean()-json.loads(FREEZE.read_text())["validation_uniform"]) < 1e-12
    for k, fold in enumerate(np.array_split(keys,3)):
        held = np.isin(d.keys,fold)
        model = train(d,np.flatnonzero(~held))
        delta[held] = predict(model,d,np.flatnonzero(held))
        print("Completed out-of-fold predictions",k+1,flush=True)
    delta = d.expand(delta)
    np.save(OUT/"val/delta.npy",delta)
    final = train(d,np.arange(len(d.cols)))
    torch.save(final.state_dict(),MODEL)
    print("Validation, previous and unattenuated",
          float(tied(base,d.y).mean()),float(tied(base+delta,d.y).mean()),digest(MODEL),flush=True)


def apply():
    d = Dataset("paper")
    model = Finalists()
    model.load_state_dict(torch.load(MODEL,weights_only=True))
    np.save(OUT/"paper/delta.npy",d.expand(predict(model.eval(),d,np.arange(len(d.cols)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","paper"])
    args = p.parse_args()
    torch.set_num_threads(2)
    split = "val" if args.action == "fit" else "paper"
    prepare(split)
    fit() if split == "val" else apply()
