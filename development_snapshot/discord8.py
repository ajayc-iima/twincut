"""Learn an antisymmetric tournament from the fingerprint evidence on rival-specific bits."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import argparse
import json

import numpy as np
import torch
from torch import nn
from scipy.special import logit
from likelihood8 import ROOT, WORK, CACHE, load_data

OUT = WORK / "discord8"
K = 10
torch.set_num_threads(2)


def bit_evidence(x, probabilities, prior, reliability):
    # The score at (i,j) only uses bits present in i and absent in j.
    # Exceedance counts represent the empirical distribution without an unstable
    # quantile estimate when two very similar candidates differ on only one bit.
    p = probabilities
    enrichment = np.tanh((logit(p.clip(1e-6, 1-1e-6))-logit(prior))/4)
    functions = np.stack([np.ones_like(p), p, np.sqrt(p), p*p, p>.03, p>.12,
                          p>.3, p>.6, p>.85, enrichment, enrichment**2,
                          reliability, p*reliability, -np.log(prior)/8], axis=0)
    wx = functions[:, None, :] * x[None, :, :]
    overlaps = wx @ x.T
    exclusive = wx.sum(2)[:, :, None]-overlaps
    count = exclusive[0].clip(0)
    exclusive[1:] /= 1. + count
    exclusive[0] = np.log1p(count) / 4
    union = x.sum(1)[:, None] + x.sum(1) - overlaps[0]
    common = overlaps[1]/(1+overlaps[0])
    return np.concatenate([exclusive, (overlaps[0]/np.maximum(union, 1))[None],common[None]],axis=0).transpose(1,2,0)


def generate(fold):
    packed, entries, base, prob, order, total = load_data(fold)
    with np.load(WORK / "round3/bitcal3/coefficients.npz") as fit:
        prior = fit["prior"]
        weight = fit["weight"]
    size = len(base)
    feat = np.lib.format.open_memmap(OUT/f"{fold}_pair.npy", "w+", "float16", (size,K,K,16))
    col = np.full((size,K), -1, dtype="int16")
    for j, (ix, candidates) in enumerate(entries):
        for i in ix:
            s = base[i,:len(candidates)]
            cut = np.partition(s, max(0,len(s)-K))[max(0,len(s)-K)]
            chosen = np.flatnonzero(s>=cut)
            if len(chosen)>K:
                chosen = np.flatnonzero(s>cut)
            col[i,:len(chosen)] = chosen
            if len(chosen)<2:
                continue
            active_packed = packed[candidates[chosen]]
            active = np.unpackbits(np.bitwise_or.reduce(active_packed, axis=0)).astype(bool)
            x = np.unpackbits(active_packed, axis=1)[:,active].astype("f")
            feat[i,:len(x),:len(x)] = bit_evidence(x,prob[order[i],active],prior[active],weight[active])
        if (j+1)%800 == 0:
            print(fold,j+1,total,flush=True)
    feat.flush()
    np.save(OUT/f"{fold}_columns.npy", col)


class Tournament(nn.Module):
    def __init__(self):
        super().__init__()
        # Coefficients and shapes may depend on whether the rival lacks strong
        # peaks, the two molecules' overlap, and acquisition quality.
        self.pair = nn.Sequential(nn.Linear(35,48),nn.LayerNorm(48),nn.GELU(),
                                  nn.Linear(48,24),nn.GELU(),nn.Linear(24,1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)

    def forward(self, pair, context, prior, valid):
        rev = pair.transpose(1,2)
        c = context[:,None,None].expand(-1,K,K,-1)
        raw = self.pair(torch.cat([pair,rev,c],dim=-1)).squeeze(-1)
        score = raw - raw.transpose(1,2)
        rivals = torch.softmax(prior.masked_fill(~valid,-1e4),dim=1)
        correction = torch.bmm(score,rivals.unsqueeze(-1)).squeeze(-1)
        return (3*torch.tanh(correction/3)).masked_fill(~valid,0)


class Data:
    def __init__(self,fold):
        self.f = np.load(OUT/f"{fold}_pair.npy",mmap_mode="r")
        self.cols = np.load(OUT/f"{fold}_columns.npy")
        self.base = np.load(WORK/f"round6/{fold}/round4.npy",mmap_mode="r")
        split = "val" if fold=="val" else "test"
        with np.load(ROOT/f"results/mist_v2_cosine_full_{split}.scores.npz") as inp:
            rows, q, count = inp["rows"], inp["query_ids"], inp["counts"]
            if fold=="val":
                self.y=inp["labels"]
                self.keys=np.load(CACHE/"inchikeys.npy",mmap_mode="r")[np.load(CACHE/"query_molecule_indices.npy")[q]]
        if fold=="paper":
            count=np.load(WORK/"paper_table3/counts.npy")
        peaks=np.load(CACHE/"peaks.npy",mmap_mode="r")[rows]
        meta=np.load(CACHE/"formula_features.npy",mmap_mode="r")[rows]
        npeak=((peaks[:,1:,1]>0)&(peaks[:,1:,0]<peaks[:,:1,0]-1.5)).sum(1)
        self.context=np.stack([np.log1p(npeak)/4, np.log1p(count)/5, meta[:,121]],axis=1).astype("f")
        self.valid=self.cols>=0
        self.prior=np.where(self.valid,np.take_along_axis(self.base,self.cols.clip(0),1),-1e4)
        if fold=="val":
            index=np.arange(len(self.cols))
            y=self.y.argmax(1)
            target=self.cols==y[:,None]
            self.target=np.where(target.any(1),target.argmax(1),K)
            rest=np.array(self.base)
            ii,jj=np.where(self.valid)
            rest[ii,self.cols[ii,jj]]=-np.inf
            # The outsider bucket collects all unmodified logits, exactly as in
            # the full-candidate cross entropy, up to constants.
            from scipy.special import logsumexp
            self.rest=logsumexp(rest,axis=1).clip(-1e4)
    def batch(self,ix):
        return tuple(torch.from_numpy(arr) for arr in (
            np.array(self.f[ix],dtype="float32"),self.context[ix],self.prior[ix],self.valid[ix]))


def train(data,ids):
    torch.manual_seed(811)
    rng=np.random.default_rng(811)
    model=Tournament()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.02)
    groups={}
    for i in ids:
        groups.setdefault(data.keys[i],[]).append(i)
    for epoch in range(10):
        order=np.concatenate([rng.choice(ix,min(len(ix),4),replace=False) for ix in groups.values()])
        rng.shuffle(order)
        for start in range(0,len(order),96):
            batch=order[start:start+96]
            inputs=data.batch(batch)
            d=model(*inputs)
            s=torch.cat([inputs[2]+d,torch.from_numpy(data.rest[batch,None])],dim=1)
            loss=nn.functional.cross_entropy(s,torch.from_numpy(data.target[batch]))+.025*d.square().mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model,data,ids):
    result = np.empty((len(ids),K),"f")
    for start in range(0,len(ids),128):
        batch=ids[start:start+128]
        result[start:start+len(batch)] = model(*data.batch(batch)).numpy()
    return result


def expand(data,ds):
    full=np.zeros(data.base.shape,"f")
    i,j=np.where(data.valid)
    full[i,data.cols[i,j]]=ds[i,j]
    return full


def train_validate():
    data=Data("val")
    groups=np.unique(data.keys)
    folds=np.array_split(np.random.default_rng(337).permutation(groups),3)
    delta=np.zeros(data.cols.shape,"f")
    choices=(0.,.25,.5,1.)
    splits=[]
    for i, groups in enumerate(folds):
        valid=np.isin(data.keys,groups)
        splits.append(valid)
        net=train(data,np.flatnonzero(~valid))
        delta[valid]=predict(net,data,np.flatnonzero(valid))
        print("finished validation fold",i+1,flush=True)
    full=expand(data,delta)
    np.save(OUT/"val_oof_delta.npy", full)
    hits=[]
    for w in choices:
        s=data.base+w*full
        t=s==s.max(1)[:,None]
        hits.append((t&data.y).sum(1)/t.sum(1))
    h=np.stack(hits)
    results=[dict(weight=w,uniform_hit1=float(np.mean(vec))) for w,vec in zip(choices,h)]
    # Report direct fixed-weight out-of-fold accuracy for all options. Because
    # all folds share training examples, these do not constitute an untouched
    # second validation set for selecting the attenuation.
    winner=h.mean(1).argmax()
    model=train(data,np.arange(len(data.cols)))
    torch.save(model.state_dict(),OUT/"model.pt")
    record=dict(validation=results,weight=choices[winner],
                folds=[dict(before=float(h[0,v].mean()),after=float(h[winner,v].mean())) for v in splits])
    (OUT/"freeze.json").write_text(json.dumps(record,indent=2))
    print(record,flush=True)


def apply():
    data=Data("paper")
    model=Tournament()
    model.load_state_dict(torch.load(OUT/"model.pt",weights_only=True))
    d=predict(model.eval(),data,np.arange(len(data.cols)))
    np.save(OUT/"paper_delta.npy",expand(data,d))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("val","train","paper"))
    command=parser.parse_args().command
    OUT.mkdir(exist_ok=True)
    if command=="train":
        train_validate()
    elif command=="paper":
        if not (OUT/"freeze.json").exists(): raise RuntimeError("Freeze validation first.")
        generate(command)
        apply()
    else:
        generate(command)

