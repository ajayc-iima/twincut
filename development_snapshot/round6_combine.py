"""Freeze additive spectral corrections against validation, then score exact Table 3."""
from round3_geometry import WORK,PAPER,ROOT
from paper_quicksort import numpy124_argsort
import numpy as np
import json
R=ROOT/"results"
def load(fold):
    path=WORK/"round6"/fold
    base=np.load(path/"round4.npy")
    if fold=="val":
        with np.load(R/"mist_v2_cosine_full_val.scores.npz") as f:
            y,c=f["labels"],f["counts"]
    else:
        y,c=[np.load(PAPER/(n+".npy")) for n in ("labels","counts")]
    mask=np.arange(256)<c[:,None]
    assert np.array_equal(mask,np.isfinite(base))
    experts=[]
    for filename in (path/"analog.npy",path/"simulator.npy",WORK/f"forward5_{fold}.npy"):
        a=np.load(filename)
        assert np.isfinite(a[mask]).all()
        a[~mask]=0
        a-=(a.sum(1,dtype="d")/c)[:,None]
        a[~mask]=0
        a/=np.maximum(np.sqrt((a*a).sum(1)/c),.001)[:,None]
        experts.append(a.clip(-8,8))
    return base,y,c,experts
def metric(s,y):
    t=s==s.max(1)[:,None]
    return ((t&y).sum(1)/t.sum(1)).mean()
base,y,c,experts=load("val")
score=base.copy()
weights=[]
for a in experts:
    options=(0.,.125,.25,.5,.75,1.,1.5)
    w=max(options,key=lambda w:metric(score+w*a,y))
    weights.append(w)
    score+=w*a
summary=dict(names=["analog","simulator","fragment"],weights=weights,val_before=metric(base,y),val_after=metric(score,y))
(R/"round6_freeze.json").write_text(json.dumps(summary,indent=2))
base,y,c,experts=load("paper")
score=base+sum(w*a for w,a in zip(weights,experts))
def hits(s):
    return np.array([[int(y[i,numpy124_argsort(s[i,:n].tolist())[::-1][:k]].any()) for k in (1,5,20,50,100)] for i,n in enumerate(c)])
prev,new=hits(base),hits(score)
_,g=np.unique(np.load(PAPER/"keys.npy")[np.load(PAPER/"target.npy")],return_inverse=True)
size=np.bincount(g); diff=new[:,0]-prev[:,0]; total=np.bincount(g,weights=diff)
rng=np.random.default_rng(6)
boot=[]
for _ in range(3000):
    ix=rng.integers(len(size),size=len(size))
    boot.append(total[ix].sum()/size[ix].sum())
summary.update(k=[1,5,20,50,100],previous=prev.mean(0).tolist(),new=new.mean(0).tolist(),extra=int(diff.sum()),ci=np.quantile(boot,[.025,.975]).tolist(),uniform=metric(score,y))
(R/"round6_exact.json").write_text(json.dumps(summary,indent=2))
print(summary)
