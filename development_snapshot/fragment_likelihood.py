"""Conditioned fragment detection likelihood with same-formula contrastive training."""
import argparse
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ion_response8 import ROOT, WORK, cache, conditions, events, folded, make_vocab

OUT = WORK / "fragment_likelihood"
MODEL = ROOT / "references/fragment_likelihood.pt"
SEED = 1041


def observation(peaks, lookup):
    out = np.zeros((len(peaks), lookup.max() + 1), np.float32)
    bins, weights = next(events(peaks))
    token = lookup[bins]
    i, j = np.where((token >= 0) & (weights > 0))
    out[i, token[i, j]] = 1
    return out


class Detector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.graph = nn.Sequential(nn.Linear(2048, 128), nn.LayerNorm(128), nn.GELU())
        self.condition = nn.Embedding(20, 128)
        self.out = nn.Linear(128, width)

    def forward(self, bits, condition):
        return self.out(F.gelu(self.graph(bits) + self.condition(condition)))


def likelihood(logits, y):
    # Independent Bernoulli detection events. The softplus term charges for
    # predicting every fragment, including fragments absent from the observation.
    return (logits * y).sum(-1) - F.softplus(logits).sum(-1)


def fit(epochs, hard_negatives=None, *, model_type=Detector, observe=observation,
        log_likelihood=likelihood, checkpoint=MODEL):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    rows = np.flatnonzero(cache("folds") == 0)
    queries = cache("query_ids")[rows]
    groups = {}
    for row, query in zip(rows, queries):
        groups.setdefault(int(query), []).append(row)
    lookup = make_vocab(rows)[0]
    features = cache("fingerprints_packed")
    offsets, pool, pos = (cache(n) for n in ("candidate_offsets","candidate_indices","candidate_positive"))
    molecules = cache("query_molecule_indices")
    peaks = cache("peaks")
    model = model_type(int(lookup.max()+1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    for epoch in range(epochs):
        q = rng.permutation(list(groups))
        loss_sum = 0.
        for start in range(0,len(q),128):
            batch = q[start:start+128]
            r = np.asarray([rng.choice(groups[i]) for i in batch])
            ids = np.repeat(molecules[batch,None], 5, axis=1)
            valid = np.zeros(ids.shape, bool)
            valid[:,0] = True
            if epoch:
                for j, query in enumerate(batch):
                    sl = slice(offsets[query], offsets[query+1])
                    negatives = pool[sl][~pos[sl].astype(bool)]
                    take = min(len(negatives),4)
                    source = negatives if hard_negatives is None else hard_negatives[int(query)]
                    ids[j,1:1+take] = rng.choice(source,take,replace=False)
                    valid[j,1:1+take] = True
            if not epoch:
                ids, valid = ids[:,:1], valid[:,:1]
            y = torch.from_numpy(observe(peaks[r],lookup))
            c = torch.from_numpy(conditions(r))
            logits = model(folded(features[ids.ravel()]),c.repeat_interleave(ids.shape[1]))
            logits = logits.reshape(len(batch),ids.shape[1],-1)
            ll = log_likelihood(logits,y[:,None])
            loss = -ll[:,0].mean() / 20
            if epoch:
                loss = loss + F.cross_entropy((ll/3).masked_fill(~torch.from_numpy(valid),-torch.inf),
                                              torch.zeros(len(batch),dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(batch)
        print(f"Epoch {epoch+1} loss {loss_sum/len(q):.4f}",flush=True)
    torch.save({"model":model.state_dict(),"lookup":torch.from_numpy(lookup),"epochs":epochs},checkpoint)


@torch.inference_mode()
def score(split):
    from likelihood8 import load_data
    packed, groups, base, _, _, _ = load_data(split)
    state = torch.load(MODEL,weights_only=True)
    lookup = state["lookup"].numpy()
    model = Detector(int(lookup.max()+1))
    model.load_state_dict(state["model"])
    model.eval()
    rows = np.flatnonzero(cache("folds") == (1 if split=="val" else 2))
    y = torch.from_numpy(observation(cache("peaks")[rows],lookup))
    c = conditions(rows)
    out = np.full_like(base,-np.inf)
    for ix, ids in groups:
        ix = np.asarray(ix)
        bits = folded(packed[ids])
        for condition in np.unique(c[ix]):
            group = ix[c[ix]==condition]
            logits = model(bits,torch.full((len(ids),),int(condition)))
            out[group,:len(ids)] = (y[group] @ logits.T - F.softplus(logits).sum(1)).numpy()
    np.testing.assert_array_equal(np.isfinite(out),np.isfinite(base))
    np.save(OUT/(split+".npy"),out)


def evaluate(split):
    from round8_evaluate import load, normalized, official, tied, digest
    _,y,valid,keys = load(split)
    p = WORK/"finalist9"/split
    base = np.load(p/"incumbent.npy") + np.load(p/"delta.npy")
    record = ROOT/"results/fragment_likelihood_validation.json"
    if split=="val":
        d,floor = normalized(OUT/"val.npy",valid,None)
        weights = [0.,.125,.25,.5,1.,2.]
        h = np.stack([tied(base+w*d,y) for w in weights])
        groups = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)),3)
        oof = np.empty(len(y))
        selected = []
        for group in groups:
            held = np.isin(keys,group)
            best = h[:,~held].mean(1).argmax()
            oof[held] = h[best,held]
            selected.append(weights[best])
        best = int(h.mean(1).argmax())
        weight = weights[best] if oof.mean()>h[0].mean() else 0.
        result = dict(grid=weights, validation=h.mean(1).tolist(), grouped=float(oof.mean()),
                      grouped_weights=selected, weight=weight, floor=floor, checkpoint=digest(MODEL))
    else:
        frozen = json.loads(record.read_text())
        assert digest(MODEL)==frozen["checkpoint"] and frozen["weight"]>0
        d,_ = normalized(OUT/"paper.npy",valid,frozen["floor"])
        old = official(base,y,valid)
        assert old.sum(0).tolist()==[11174,14617,15640]
        new = official(base+frozen["weight"]*d,y,valid)
        result = dict(spectra=len(y), weight=frozen["weight"], baseline=old.mean(0).tolist(),
                      metrics=new.mean(0).tolist(), counts=new.sum(0).tolist(),
                      delta=(new-old).sum(0).tolist())
        record = ROOT/"results/fragment_likelihood_exact.json"
    record.write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["develop","paper"])
    parser.add_argument("--epochs",type=int,default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if args.stage=="develop":
        fit(args.epochs)
        score("val")
        evaluate("val")
    else:
        frozen = json.loads((ROOT/"results/fragment_likelihood_validation.json").read_text())
        if frozen["weight"]<=0:
            parser.error("The validation-selected weight is zero.")
        score("paper")
        evaluate("paper")
