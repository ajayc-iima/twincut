"""Learn a bounded, candidate-specific residual on the frozen round-four ranking."""
import json
import hashlib
import numpy as np
import torch
from torch import nn
from round3_geometry import WORK,ROOT,CACHE,PAPER
from paper_quicksort import numpy124_argsort

R=ROOT/"results"
DEST=ROOT/"references"/"candidate_gate7.pt"
torch.set_num_threads(2)
def dataset(split):
    path=WORK/"round6"/split
    base=np.load(path/"round4.npy")
    with np.load(R/f"mist_v2_cosine_full_{'val' if split=='val' else 'test'}.scores.npz") as f:
        rows=f["rows"];q=f["query_ids"];y=f["labels"];c=f["counts"]
    if split=="paper":
        y=np.load(PAPER/"labels.npy");c=np.load(PAPER/"counts.npy")
    mask=np.arange(base.shape[1])<c[:,None]
    assert np.array_equal(mask,np.isfinite(base)) and np.all(y.sum(1)==1)
    cols=[]
    for name in (path/"analog.npy",path/"simulator.npy",WORK/f"forward5_{split}.npy"):
        a=np.load(name);assert np.array_equal(np.isfinite(a),mask)
        a[~mask]=0
        mean=a.sum(1,dtype="d")/c
        scale=np.sqrt(np.maximum((a*a).sum(1)/c-mean**2,0)).clip(.001)
        z=np.clip((a-mean[:,None])/scale[:,None],-8,8).astype("f")
        best=np.where(mask,z,-np.inf).max(1)
        cols.extend([z,np.log1p(np.maximum(0,best[:,None]-z))])
    gap=np.minimum(12,base.max(1)[:,None]-base)
    cols.extend([gap/4,np.where(mask,base,0).clip(-15,15)/5])
    peaks=np.load(CACHE/"peaks.npy",mmap_mode="r")[rows]
    npeak=((peaks[:,1:,1]>0)&(peaks[:,1:,0]<peaks[:,:1,0]-1.5)).sum(1)
    meta=np.load(CACHE/"formula_features.npy",mmap_mode="r")[rows]
    context=np.column_stack([np.log1p(npeak)/4,np.log1p(c)/5,meta[:,121],meta[:,119],base.max(1)/6])
    if split=="paper": keys=np.load(PAPER/"keys.npy")[np.load(PAPER/"target.npy")]
    else: keys=np.load(CACHE/"inchikeys.npy",mmap_mode="r")[np.load(CACHE/"query_molecule_indices.npy")[q]]
    return tuple(torch.from_numpy(np.asarray(v,dtype="f")) for v in (np.stack(cols,-1),context,base)),y,c,keys

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.candidate=nn.Linear(8,32)
        self.context=nn.Linear(5,32)
        self.out=nn.Sequential(nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,4))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
    def forward(self,x,c,b):
        h=self.out(self.candidate(x)+self.context(c)[:,None,:])
        v=(h[:,:,:3].tanh()*x[:,:,::2][:,:,:3]).sum(-1)+h[:,:,3]
        return b+3*torch.tanh(v/3)

def fit(data,y,keys,ids):
    torch.manual_seed(709);rng=np.random.default_rng(709)
    net=Gate();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    groups={}
    for i in ids: groups.setdefault(keys[i],[]).append(i)
    for epoch in range(7):
        order=np.concatenate([rng.choice(v,min(len(v),4),replace=False) for v in groups.values()])
        rng.shuffle(order)
        for batch in np.array_split(order,max(1,len(order)//80)):
            scores=net(*(v[batch] for v in data))
            targets=torch.from_numpy(y[batch].argmax(1))
            pos=scores.gather(1,targets[:,None]).flatten()
            neg=scores.masked_fill(torch.from_numpy(y[batch]),-torch.inf).amax(1)
            loss=nn.functional.cross_entropy(scores,targets)+.35*nn.functional.softplus(neg-pos).mean()
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()

@torch.no_grad()
def predict(net,data,ids):
    return np.concatenate([net(*(v[b] for v in data)).numpy() for b in np.array_split(ids,max(1,len(ids)//96))])
def tied(s,y):
    top=s==s.max(1)[:,None]
    return float(((top*y).sum(1)/top.sum(1)).mean())

def main():
    data,y,c,keys=dataset("val")
    groups=np.random.default_rng(337).permutation(np.unique(keys))
    oof=np.empty((len(y),256),"f")
    for fold in np.array_split(groups,3):
        valid=np.isin(keys,fold)
        net=fit(data,y,keys,np.flatnonzero(~valid))
        oof[valid]=predict(net,data,np.flatnonzero(valid))
    baseline=data[-1].numpy()
    validation=[tied(baseline,y),tied(oof,y)]
    net=fit(data,y,keys,np.arange(len(y)))
    torch.save(net.state_dict(),DEST)
    record=dict(validation_uniform=validation,model_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),seed=709,fold_seed=337)
    (R/"gate7_freeze.json").write_text(json.dumps(record,indent=2))
    print(record,flush=True)
    del data,oof
    data,y,c,keys=dataset("paper")
    proposed=predict(net,data,np.arange(len(c)))
    def evaluate(matrix):
        hits=[]
        for i,n in enumerate(c):
            order=numpy124_argsort(matrix[i,:n].tolist())[::-1]
            hits.append([y[i,order[:k]].any() for k in (1,5,20)])
        return np.asarray(hits,dtype=int)
    old=evaluate(data[-1].numpy()); new=evaluate(proposed)
    delta=new[:,0]-old[:,0]
    _,g=np.unique(keys,return_inverse=True)
    ds=np.bincount(g,weights=delta);ns=np.bincount(g);rng=np.random.default_rng(710)
    boot=[]
    for _ in range(3000):
        sample=rng.integers(len(ns),size=len(ns));boot.append(ds[sample].sum()/ns[sample].sum())
    record.update(spectra=len(y),k=[1,5,20],baseline=old.mean(0).tolist(),proposed=new.mean(0).tolist(),correct=new.sum(0).tolist(),extra=int(delta.sum()),paired95=np.quantile(boot,[.025,.975]).tolist(),uniform=tied(proposed,y))
    (R/"gate7_exact.json").write_text(json.dumps(record,indent=2))
    print(record)
if __name__=="__main__":main()
