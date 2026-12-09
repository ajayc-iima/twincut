"""A validation-only loss ablation on fixed experts, group folds and calibration spectra."""
import json
from stack_v2 import EXPERTS, RESULTS, CACHE, SEED, read_inputs, gates, fit_weights, mixture
import numpy as np
import torch


def smooth(scores, b, ids, initial, seed):
    rng=np.random.default_rng(seed)
    x=torch.from_numpy(np.stack([v[ids] for v in scores],axis=2))
    counts=torch.from_numpy(b["counts"][ids].astype(np.int64))
    gate=torch.from_numpy(gates(counts.numpy()))[:,None]
    target=torch.from_numpy(b["labels"][ids].argmax(1))
    weight=torch.nn.Parameter(torch.tensor(initial))
    initial=torch.tensor(initial)
    opt=torch.optim.Adam([weight],lr=.015)
    width=x.shape[2]
    for step in range(150):
        rows=rng.choice(len(ids),256,replace=False)
        w=weight[:width]+gate[rows]*weight[width:]
        logits=torch.bmm(x[rows],w[:,:,None]).squeeze(2)
        valid=torch.arange(logits.shape[1])[None,:]<counts[rows,None]
        pos=target[rows,None]
        delta=logits-logits.gather(1,pos)
        opponents=valid.scatter(1,pos,False)
        temp=.08+.42*np.exp(-step/40)
        rank=1+(torch.sigmoid(delta/temp)*opponents).sum(1)
        penalty=(torch.sigmoid((rank-1.5)/.5)+torch.sigmoid((rank-5.5)/.5)).mean()/2
        margin=(torch.relu(delta+.25)*opponents).sum(1)/(counts[rows]-1).clamp_min(1)
        loss=penalty+.01*margin.mean()+.005*(weight-initial).square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weight.detach().numpy()


def metrics(s,b,rows):
    y=b["labels"][rows]
    valid=np.arange(s.shape[1])[None,:]<b["counts"][rows,None]
    gold=s[y][:,None]
    above=((s>gold)&valid).sum(1)
    equal=((s==gold)&valid).sum(1)
    return np.stack([np.clip((k-above)/equal,0,1) for k in (1,5)])


def main():
    torch.set_num_threads(2)
    b,x,_=read_inputs("val",EXPERTS)
    mol=np.load(CACHE/"query_molecule_indices.npy")[b["query_ids"]]
    _,grp=np.unique(np.load(CACHE/"inchikeys.npy",mmap_mode="r")[mol],return_inverse=True)
    rng=np.random.default_rng(SEED)
    g=np.arange(grp.max()+1)
    rng.shuffle(g)
    fold=np.empty_like(g)
    fold[g]=np.arange(len(g))%3
    split=fold[grp]
    perm=rng.permutation(len(grp))
    first=perm[np.unique(grp[perm],return_index=True)[1]]
    extra=rng.choice(np.setdiff1d(np.arange(len(grp)),first),2000,replace=False)
    train=np.sort(np.r_[first,extra])
    oof=np.zeros((2,2,len(grp)))
    for k in range(3):
        ids=train[split[train]!=k]
        rows=np.flatnonzero(split==k)
        w=fit_weights(x,b,ids,True)
        for j,params in enumerate((w,smooth(x,b,ids,w,7+k))):
            oof[j][:,rows]=metrics(mixture(x,rows,params,b["counts"]),b,rows)
    info=dict(fold="validation only",n=len(grp),metric="expected hit under uniform ties",
              columns=["Hit@1","Hit@5"],listwise_ce=oof[0].mean(1).tolist(),
              smooth_rank=oof[1].mean(1).tolist(),delta_pp=(100*(oof[1]-oof[0]).mean(1)).tolist(),
              method="same 3 molecule-group folds, same initialization and calibration sample; 150 Adam steps of joint smooth top-1/5 surrogate + margin and weight regularization")
    sizes=np.bincount(grp)
    sums=np.stack([np.bincount(grp,weights=values) for values in oof[1]-oof[0]])
    boot=[]
    for _ in range(2000):
        sample=rng.integers(0,len(sizes),len(sizes))
        boot.append(100*sums[:,sample].sum(1)/sizes[sample].sum())
    info["delta_pp_paired_molecule_95_ci"]=np.quantile(boot,[.025,.975],axis=0).T.tolist()
    (RESULTS/"smoothrank_validation.json").write_text(json.dumps(info,indent=2))
    print(info)

if __name__=="__main__":
    main()

