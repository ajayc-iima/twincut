"""Test Gemini's pool-typicality hypothesis as an explicit prior, separate from spectral evidence."""
from round3_geometry import ROOT,BASE,PAPER
from scipy.linalg import cho_factor,cho_solve
from paper_quicksort import numpy124_argsort
from pathlib import Path
import json,numpy as np
R=ROOT/"results"
def paper_norm():
    ids=np.load(PAPER/"pool.npy");fp=np.load(PAPER/"fp.npy",mmap_mode="r")
    groups={}
    for i,row in enumerate(ids): groups.setdefault(row.tobytes(),[]).append(i)
    norm=np.zeros(ids.shape,"f")
    for rows in groups.values():
        keys=ids[rows[0]];keys=keys[keys>=0]
        bits,inv=np.unique(fp[keys],axis=0,return_inverse=True)
        b=np.unpackbits(bits,axis=1).astype("f");f=b.mean(0)
        act=(f>0)&(f<1)
        if act.any():
            x=(b[:,act]-f[act])*(.04+f[act]*(1-f[act]))**(-.25)
            g=x@x.T;s=g.copy();s.flat[::len(g)+1]+=max(1.,.65*np.trace(g)/len(g))
            n=cho_solve(cho_factor(s,check_finite=False),g,check_finite=False).diagonal().clip(0)
            norm[rows,:len(keys)]=n[inv]
    return norm
def prepare(fold):
    if fold=="val":
        norm=np.load(ROOT/"cache_norm/norm_val.npy")
        with np.load(R/"mist_v2_cosine_full_val.scores.npz") as a: y,c=a["labels"],a["counts"]
    else:
        norm=paper_norm();y=np.load(PAPER/"labels.npy");c=np.load(PAPER/"counts.npy")
    valid=np.arange(256)<c[:,None]
    z=-norm.copy();z[~valid]=0;z-=(z.sum(1,dtype="d")/c)[:,None];z[~valid]=0
    z/=np.sqrt((z*z).sum(1)/c).clip(1e-7)[:,None]
    return np.load(BASE/fold/"primary.npy"),z,y,c

def main():
    base,z,y,c=prepare("val"); weights=[]; grid=[-1.,-.5,-.25,0.,.25,.5,1.,2.]
    for sel in (c<256,c==256):
        metrics=[]
        for w in grid:
            v=base[sel]+z[sel]*w;t=v==v.max(1)[:,None]
            metrics.append(float(((t*y[sel]).sum(1)/t.sum(1)).mean()))
        weights.append(grid[max(range(len(grid)),key=lambda i:(metrics[i],-abs(grid[i])))])
    (R/"gemini_prior4_freeze.json").write_text(json.dumps(dict(weights=weights,grid=grid,fold="grouped out-of-fold validation logits; counts below 256 and equal to 256"),indent=2))
    base,z,y,c=prepare("paper");scores=base+np.where(c<256,*weights).astype("f")[:,None]*z
    from collections import Counter
    pairs=[];tied=[]
    for i,n in enumerate(c):
        row=[]
        for s in (base[i,:n],scores[i,:n]):
            order=numpy124_argsort(s.tolist())[::-1];row.append([int(y[i,order[:k]].any()) for k in (1,5,20)])
        top=s==s.max();tied.append((top*y[i,:n]).sum()/top.sum());pairs.append(row)
    a=np.array(pairs);diff=a[:,1,0]-a[:,0,0]
    _,g=np.unique(np.load(PAPER/"keys.npy")[np.load(PAPER/"target.npy")],return_inverse=True)
    sz=np.bincount(g);sums=np.bincount(g,weights=diff);rng=np.random.default_rng(42);ds=[]
    for _ in range(3000):
        d=rng.integers(len(sz),size=len(sz));ds.append(sums[d].sum()/sz[d].sum())
    info=dict(weights=weights,previous=a[:,0].mean(0).tolist(),new=a[:,1].mean(0).tolist(),extra_correct=int(diff.sum()),uniform=float(np.mean(tied)),paired_gain95=np.quantile(ds,[.025,.975]).tolist())
    (R/"gemini_prior4_exact.json").write_text(json.dumps(info,indent=2));print(info)
if __name__=="__main__":main()
