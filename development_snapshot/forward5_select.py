"""Select an additive coefficient on molecule-grouped OOF validation; freeze before test."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from paper_quicksort import numpy124_argsort
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/"work"; RESULTS=ROOT/"results"; PAPER=WORK/"paper_table3"; CACHE=WORK/"massspecgym_data/cache"
FREEZE=RESULTS/"forward5_freeze.json"
GRID=[0.,.125,.25,.5,1.,2.,4.]
def data(fold):
    s=np.load(WORK/"round6"/fold/"round4.npy")
    f=np.load(WORK/f"forward5_{fold}.npy")
    valid=np.isfinite(s)
    assert np.array_equal(valid,np.isfinite(f))
    # Normalize the magnitude among shortlisted candidates so one coefficient can
    # combine a well-explained spectrum and one having fewer observed fragment peaks.
    top32=np.partition(np.where(valid,f,0),-min(32,f.shape[1]),axis=1)[:,-32:]
    f/=np.maximum(.08,top32.std(1,keepdims=True))
    f[~valid]=0
    if fold=="val":
        a=np.load(RESULTS/"mist_v2_cosine_full_val.scores.npz")
        labels=a["labels"];q=a["query_ids"]
        keys=np.load(CACHE/"inchikeys.npy",mmap_mode="r")[np.load(CACHE/"query_molecule_indices.npy",mmap_mode="r")[q]]
    else:
        labels=np.load(PAPER/"labels.npy");keys=np.load(PAPER/"keys.npy",mmap_mode="r")[np.load(PAPER/"target.npy")]
    _,groups=np.unique(keys,return_inverse=True)
    return s,f,labels,groups

def tie(s,y):
    mask=s==s.max(1,keepdims=True)
    return (mask*y).sum(1)/mask.sum(1)

def ci(hit,grp):
    rng=np.random.default_rng(927)
    sums=np.bincount(grp,weights=hit); sizes=np.bincount(grp)
    d=[]
    for _ in range(2000):
        draw=rng.integers(0,len(sizes),len(sizes));d.append(sums[draw].sum()/sizes[draw].sum())
    return np.quantile(d,[.025,.975]).tolist()

def select():
    s,f,y,g=data("val")
    h=np.array([tie(s+w*f,y) for w in GRID])
    splits=np.random.default_rng(3817).permutation(g.max()+1)%3
    choices=[];oof=np.zeros(len(g))
    for fold in range(3):
        test=splits[g]==fold
        j=h[:,~test].mean(1).argmax()
        choices.append(GRID[j]);oof[test]=h[j,test]
    j=h.mean(1).argmax()
    info=dict(grid=GRID,expected_top1=h.mean(1).tolist(),chosen=GRID[j],fold_weights=choices,
              grouped_validation_baseline=float(h[0].mean()),grouped_validation_oof=float(oof.mean()),
              grouped_validation_paired_interval=ci(oof-h[0],g), fold="val",
              source_sha256=hashlib.sha256((ROOT/"forward5.py").read_bytes()).hexdigest())
    FREEZE.write_text(json.dumps(info,indent=2));print(info,flush=True)

def evaluate():
    info=json.loads(FREEZE.read_text())
    assert info["source_sha256"]==hashlib.sha256((ROOT/"forward5.py").read_bytes()).hexdigest()
    s,f,y,g=data("paper");z=s+info["chosen"]*f
    h=[]
    for i in range(len(s)):
        valid=np.isfinite(s[i]);a=[]
        for scores in(s[i,valid],z[i,valid]):
            order=numpy124_argsort(scores.tolist())[::-1]
            a.append([y[i,order[:k]].any() for k in (1,5,20)])
        h.append(a)
    h=np.asarray(h,dtype=int)
    delta=h[:,1,0]-h[:,0,0]
    obj=dict(fold="exact paper",chosen=info["chosen"],spectra=len(s),baseline=h[:,0].mean(0).tolist(),
             combined=h[:,1].mean(0).tolist(),extra_correct=int(delta.sum()),paired_interval=ci(delta,g))
    (RESULTS/"forward5_exact.json").write_text(json.dumps(obj,indent=2));print(obj,flush=True)
if __name__=="__main__":
    select() if sys.argv[1]=="val" else evaluate()
