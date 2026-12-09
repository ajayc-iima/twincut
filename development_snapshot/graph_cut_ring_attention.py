"""Attend across competing two-bond fragmentation routes and rank same-formula candidates."""
import argparse
import json
import math
import time

import graph_cut_likelihood as single
from graph_cut_likelihood import (GRID, KINDS, RESULTS, ROOT, SEEDS, WORK, Library, crossfit, digest,
                                  fill_features, incumbent, interval, load, measurements, normalized, tied, topk)
from graph_cut_panel import formula_interval, hit, normalize
from likelihood8 import load_data
import numpy as np
from numba import njit
import torch
from torch import nn

OUT = WORK/"graph_cut_ring10"
PREFIX = "graph_cut_ring"
REPORT = RESULTS/"graph_cut_ring_validation.json"


@njit
def path_counts(offsets, kinds):
    x = np.zeros((len(offsets)-1,KINDS),np.float32)
    for m in range(len(x)):
        for j in range(offsets[m],offsets[m+1]):
            x[m,kinds[j]] += 1
    return np.log1p(x)


def context(lib):
    return path_counts(lib.offsets,lib.kind)


class RouteAttention(nn.Module):
    """Ten route tokens, indexed by cut topology and product-to-parent mass ratio."""
    def __init__(self):
        super().__init__()
        width = 12
        self.route = nn.Parameter(torch.randn(10,width)*.1)
        self.count = nn.Linear(3,width)
        self.condition = nn.Embedding(20,width)
        self.qkv = nn.Linear(width,3*width)
        self.hidden = nn.Sequential(nn.Linear(width,width),nn.GELU())
        self.head = nn.Linear(width,3)
        self.background = nn.Linear(width,1)

    def rates(self, conditions, context):
        c = self.condition(conditions)
        x = self.route + self.count(context.reshape(-1,10,3)) + c[:,None]
        q,k,v = self.qkv(x).chunk(3,dim=-1)
        mix = (q @ k.transpose(1,2)/math.sqrt(q.shape[-1])).softmax(-1) @ v
        h = self.hidden(x+mix)
        return self.head(h).flatten(1).softmax(1), .02+.96*self.background(h.mean(1)).sigmoid().flatten()

    def forward(self,c,counts,features,weight,context):
        batch,n = counts.shape[:2]
        r,bg = self.rates(c.repeat_interleave(n),context)
        r = r.reshape(batch,n,KINDS)
        bg = bg.reshape(batch,n,1)
        den = (counts*r).sum(-1,keepdim=True)
        mass = (features*r[:,:,None]).sum(-1)
        ratio = torch.where(den>0,bg+(1-bg)*mass/den.clamp_min(1e-12),1.)
        return (ratio.log()*weight[:,None]).sum(-1)


def models():
    trained = []
    for seed in SEEDS:
        m = RouteAttention()
        m.load_state_dict(torch.load(ROOT/f"references/{PREFIX}_{seed}.pt",weights_only=True))
        trained.append(m.eval())
    return trained


@njit
def compare(rows,mols,where,offsets,mass,kind,c,precursor,centers,sigma,weight,rates,bg):
    out = np.zeros((len(rows),len(rates)),np.float32)
    counts = np.empty(KINDS,np.float32)
    features = np.empty((centers.shape[1],KINDS),np.float32)
    for i,r in enumerate(rows):
        counts[:] = 0
        features[:] = 0
        fill_features(r,mols[i],offsets,mass,kind,c,precursor,centers,sigma,weight,counts,features)
        for seed in range(len(rates)):
            p = rates[seed,where[i]]
            background = bg[seed,where[i]]
            total = np.dot(counts,p)
            if total:
                for j in range(features.shape[0]):
                    if not weight[r,j]:
                        break
                    v = background+(1-background)*np.dot(features[j],p)/total
                    out[i,seed] += weight[r,j]*math.log(v)
    return out


class Scorer:
    def __init__(self, split, obs):
        self.library = Library(split,OUT)
        self.context = context(self.library)
        self.models = models()
        self.obs = obs

    @torch.no_grad()
    def block(self, ix, ids):
        mol = self.library.index(ids)
        ix = np.asarray(ix)
        conditions, inv = np.unique(self.obs[0][ix],return_inverse=True)
        n = len(ids)
        c = torch.from_numpy(np.repeat(conditions,n))
        x = torch.from_numpy(np.tile(self.context[mol],(len(conditions),1)))
        rates,bg = zip(*(m.rates(c,x) for m in self.models))
        s = compare(np.repeat(ix,n),np.tile(mol,len(ix)),(inv[:,None]*n+np.arange(n)).ravel(),
                    *self.library.arrays,*self.obs,np.stack(rates),np.stack(bg))
        return s.reshape(len(ix),n,len(self.models))


def score(split):
    _, groups, base, _, _, _ = load_data(split)
    _, *obs = measurements(split)
    scorer = Scorer(split,obs)
    out = np.full((len(SEEDS),*base.shape),-np.inf,np.float32)
    start = time.monotonic()
    for ix, ids in groups:
        out[:,ix,:len(ids)] = scorer.block(ix,ids).transpose(2,0,1)
    for s,a in zip(SEEDS,out):
        np.testing.assert_array_equal(np.isfinite(base),np.isfinite(a))
        np.save(OUT/f"{split}_{s}.npy",a)
    np.save(OUT/f"{split}.npy",out.mean(0))
    return time.monotonic()-start


def panel():
    rows,*obs = measurements("val")
    mol,_,panels = single.panel_groups("val",rows)
    ring = Scorer("panel",obs)
    lib, params = Library("panel"), single.parameters()
    mist = np.load(WORK/"mist_v2_val_prob.npy",mmap_mode="r")
    with np.load(WORK/"views8/val/inputs.npz") as f:
        order = f["order"]
    fp = single.cache("fingerprints_packed")
    records = []
    for formula, group in sorted(panels.items()):
        if len(group)<2:
            continue
        ix = np.concatenate(list(group.values()))
        ids = np.array([mol[g[0]] for g in group.values()])
        target = np.repeat(np.arange(len(ids)),[len(g) for g in group.values()])
        bits = np.unpackbits(fp[ids],axis=1).astype("f")
        bits /= np.linalg.norm(bits,axis=1,keepdims=True).clip(1e-8)
        one = single.score_pairs(np.repeat(ix,len(ids)),np.tile(lib.index(ids),len(ix)),*lib.arrays,*obs,
                                 *params).mean(1).reshape(len(ix),len(ids))
        base = normalize(mist[order[ix]] @ bits.T) + 2*normalize(one)
        addition = normalize(ring.block(ix,ids).mean(-1))
        h = np.stack([hit(base+w*addition,target) for w in GRID],axis=1)
        records.append((np.repeat(formula,len(ix)),ids[target],h))
    formulas, mols, h = map(np.concatenate,zip(*records))
    _, inv = np.unique(mols,return_inverse=True)
    weights = 1/np.bincount(inv)[inv]
    oof, choices = np.empty(len(h)), []
    for fold in np.array_split(np.random.default_rng(337).permutation(np.unique(formulas)),3):
        held = np.isin(formulas,fold)
        j = np.average(h[~held],weights=weights[~held],axis=0).argmax()
        choices.append(GRID[j])
        oof[held] = h[held,j]
    return dict(spectra=len(h), molecules=len(np.unique(mols)), baseline_macro=np.average(h[:,0],weights=weights),
                combined_macro=np.average(oof,weights=weights), weights=choices,
                added_gain_95=interval(oof-h[:,0],mols,True),
                formula_clustered_added_gain_95=formula_interval(oof-h[:,0],mols,formulas))


def baseline(split,valid):
    orig = incumbent(split,valid)
    choice = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    assert choice["grouped_weights"] == [choice["weight"]]*3
    one,_ = normalized(single.OUT/f"{split}.npy",valid,choice["floor"])
    return orig,orig+choice["weight"]*one


def validate():
    elapsed = score("val")
    _, y, valid, keys = load("val")
    orig, base = baseline("val",valid)
    delta, floor = normalized(OUT/"val.npy",valid,None)
    hits = np.stack([tied(base+w*delta,y) for w in GRID])
    oof, selection = crossfit(hits,keys)
    orig_hits = tied(orig,y)
    gain = oof-orig_hits
    weight = GRID[hits.mean(1).argmax()] if oof.mean()>hits[0].mean() else 0.
    combined = base.copy()
    for fold, w in zip(np.array_split(np.random.default_rng(337).permutation(np.unique(keys)),3),selection):
        held = np.isin(keys,fold)
        combined[held] += w*delta[held]
    np.testing.assert_allclose(oof,tied(combined,y))
    isomers = panel()
    ci = interval(gain,keys)
    original_panel = json.loads((RESULTS/"graph_cut_panel.json").read_text())["baseline_macro"]
    record = dict(spectra=len(y), candidates=int(valid.sum()), raw_score_seconds=elapsed, grid=GRID,
                  grid_top1=hits.mean(1).tolist(), grouped_top1=oof.mean(), first_stage=hits[0].mean(),
                  baseline=orig_hits.mean(), weights=selection, weight=weight, floor=floor,
                  total_gain=gain.mean(), total_gain_95=ci, added_gain_95=interval(oof-hits[0],keys),
                  topk={k:[topk(orig,y,k).mean(),topk(combined,y,k).mean()] for k in (1,5,20)},
                  shortlist_recall={k:topk(combined,y,k).mean() for k in (16,32,64,96,128)},
                  seed_top1={}, isomer_panel=isomers, total_rescues=float(np.maximum(gain,0).sum()),
                  total_losses=float(np.maximum(-gain,0).sum()),
                  adopt=bool(gain.mean()>=.03 and ci[0]>0 and isomers["combined_macro"]>original_panel))
    for s in SEEDS:
        a,_ = normalized(OUT/f"val_{s}.npy",valid,floor)
        record["seed_top1"][s] = tied(base+weight*a,y).mean()
    record["hashes"] = {s:digest(ROOT/f"references/{PREFIX}_{s}.pt") for s in SEEDS}
    REPORT.write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)


def paper():
    rec = json.loads(REPORT.read_text())
    # Report the frozen challenger's public benchmark score once, as required
    # by week six. The separate adoption decision remains fixed on development.
    assert all(digest(ROOT/f"references/{PREFIX}_{s}.pt")==rec["hashes"][str(s)] for s in SEEDS)
    first = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    assert all(digest(ROOT/f"references/graph_cut_{s}.pt")==first["sha256"][str(s)] for s in SEEDS)
    single.score("paper")
    _,y,valid,keys = load("paper")
    original,base = baseline("paper",valid)
    if rec["weight"]:
        score("paper")
        addition,_ = normalized(OUT/"paper.npy",valid,rec["floor"])
        base += rec["weight"]*addition
    old = single.official(original,y,valid)
    assert old.sum(0).tolist()==[11288,14656,15721]
    new = single.official(base,y,valid)
    d = new[:,0]-old[:,0]
    _, inv = np.unique(keys,return_inverse=True)
    weights = 1/np.bincount(inv)[inv]
    record = dict(spectra=len(y), counts=new.sum(0).tolist(), metrics=new.mean(0).tolist(),
                  baseline=old.mean(0).tolist(), gain95=interval(d,keys), rescued=int((d>0).sum()),
                  molecules=len(np.unique(keys)), molecule_macro=[np.average(a[:,0],weights=weights) for a in (old,new)],
                  molecule_macro_gain95=interval(d,keys,True),
                  lost=int((d<0).sum()), development_adoption_gate=rec["adopt"], ring_weight=rec["weight"],
                  input_audit=paper_input_audit(old,new))
    (RESULTS/"graph_cut_ring_exact.json").write_text(json.dumps(record,indent=2))
    print(record,flush=True)


def paper_input_audit(old,new):
    meta = single.metadata("test")
    lookup = {r["identifier"]:i for i,r in enumerate(meta)}
    rows = np.flatnonzero(single.cache("folds")==2)
    peaks = single.cache("peaks")[rows,1:]
    seen = set()
    count_matches = 0
    same = np.zeros(len(rows),bool)
    with (WORK/"paper_table3/queries.jsonl").open() as f:
        for line in f:
            q = json.loads(line)
            i = lookup[q["id"]]
            assert i not in seen
            seen.add(i)
            mz,intensity = (np.array(q["spectrum"][k]) for k in ("mz","intensity"))
            ok = (mz>=10)&(mz<=1000)&(intensity>0)
            mz,intensity = mz[ok],intensity[ok]
            idx = np.argsort(-intensity,kind="stable")[:60]
            local = peaks[i,peaks[i,:,1]>0,0]
            if len(idx)==len(local):
                count_matches += 1
                same[i] = np.allclose(np.sort(mz[idx]),np.sort(local),rtol=0,atol=.0001)
    assert len(seen)==len(meta)==len(rows)
    return dict(same_query_ids=len(seen), same_positive_peak_count=count_matches,
                same_selected_masses_within_0001_Da=int(same.sum()),
                same_masses_top1=[old[same,0].mean(),new[same,0].mean()],
                different_masses_top1=[old[~same,0].mean(),new[~same,0].mean()],
                protocol="Exact released Table 3 candidates, labels and sorting. The incumbent scores are reused exactly. The new graph channels use the project v1.5 top-60 peak cache at the matching spectrum IDs.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","validate","paper"])
    torch.set_num_threads(2)
    {"fit":lambda:single.fit(OUT,RouteAttention,PREFIX,context),"validate":validate,"paper":paper}[parser.parse_args().stage]()
