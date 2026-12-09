"""Validation-selected spectral fingerprint duels among the frozen neural model's near leaders."""
from round3_geometry import ROOT,WORK,CACHE,PAPER,BASE
from paper_quicksort import numpy124_argsort
import csv,json
import numpy as np
R=ROOT/"results"
def run(fold,weight=None,swap=False,prior=None):
    split="val" if fold=="val" else "test"
    with np.load(R/f"mist_v2_cosine_full_{split}.scores.npz") as d:
        q=d["query_ids"]; y=d["labels"]; counts=d["counts"]
    if fold=="paper":
        pool=np.load(PAPER/"pool.npy"); fp=np.load(PAPER/"fp.npy",mmap_mode="r");y=np.load(PAPER/"labels.npy");counts=np.load(PAPER/"counts.npy")
    else:
        fp=np.load(CACHE/"fingerprints_packed.npy",mmap_mode="r")
        ids=np.load(CACHE/"candidate_indices.npy"); offsets=np.load(CACHE/"candidate_offsets.npy")
    base=np.load(BASE/fold/"primary.npy",mmap_mode="r")
    p=np.load(WORK/f"mist_v2_{split}_prob.npy",mmap_mode="r")
    names=np.load(WORK/f"data/compact/msg/{split}/part_00000/names.npy")
    lookup={s.split("_collision")[0]:i for i,s in enumerate(names)}
    with (CACHE/"metadata.tsv").open(encoding="utf8") as f:
        order=[lookup[r["identifier"]] for r in csv.DictReader(f,delimiter="\t") if r["fold"]==split]
    if swap:
        rows=np.flatnonzero(np.load(CACHE/"folds.npy")==2)
        meta=np.load(CACHE/"formula_features.npy",mmap_mode="r")[rows]
        group=np.floor(meta[:,119]*1000/25).astype(int)*2+meta[:,121].astype(int)
        rng=np.random.default_rng(419)
        source=np.array(order)
        for g in np.unique(group):
            ix=rng.permutation(np.flatnonzero(group==g))
            source[ix]=np.array(order)[np.roll(ix,1)]
        order=source
    weights=[0,.25,.5,1,2,4,8] if weight is None else [0,weight]
    rows=[]
    for i,n in enumerate(counts):
        s=base[i,:n]
        top=np.flatnonzero(s>=np.partition(s,max(0,n-12))[max(0,n-12)])
        mol=pool[i,top] if fold=="paper" else ids[offsets[q[i]]+top]
        # Average predictions on bits that distinguish each structure from each rival.
        # Unique sorted rows make the duel score invariant to candidate order and copies.
        u,inv=np.unique(fp[mol],axis=0,return_inverse=True)
        x=np.unpackbits(u,axis=1)
        active=x.max(0)!=x.min(0)
        x=x[:,active].astype("f")
        pred=p[order[i],active]
        exclusive=x.sum(1)[:,None]-x@x.T
        wx=x*pred
        evidence=(wx.sum(1)[:,None]-wx@x.T + 1.)/(exclusive+2.)
        duel=(evidence-evidence.T).mean(1)[inv]
        both=[]
        for w in weights:
            z=s.copy();z[top]+=w*duel
            if prior is not None and w: z+=prior[i,:n]
            t=z==z.max(); metric=(y[i,:n]&t).sum()/t.sum()
            if fold=="paper":
                idx=numpy124_argsort(z.tolist())[::-1]
                both.append([metric,*[int(y[i,idx[:k]].any()) for k in (1,5,20)]])
            else: both.append([metric])
        rows.append(both)
    a=np.asarray(rows)
    if fold=="val":
        v=a[:,:,0].mean(0); chosen=weights[int(v.argmax())]
        info=dict(weights=weights,validation=v.tolist(),chosen=chosen,selection="maximum validation expected Hit@1 on existing out-of-fold logits; ties prefer smaller weight")
        (R/"duel4_freeze.json").write_text(json.dumps(info,indent=2))
        print(info,flush=True);return chosen
    keys=np.load(PAPER/"keys.npy")[np.load(PAPER/"target.npy")]
    _,groups=np.unique(keys,return_inverse=True);sz=np.bincount(groups)
    diff=a[:,1,1]-a[:,0,1];sums=np.bincount(groups,weights=diff);rng=np.random.default_rng(401)
    ci=[]
    for _ in range(3000):
        draw=rng.integers(len(sz),size=len(sz));ci.append(sums[draw].sum()/sz[draw].sum())
    info=dict(weight=weight,columns=["expected_hit1","hit1","hit5","hit20"],previous=a[:,0].mean(0).tolist(),duel=a[:,1].mean(0).tolist(),paired_gain95=np.quantile(ci,[.025,.975]).tolist(),extra_correct=int(diff.sum()))
    (R/("duel4_combined.json" if prior is not None else "duel4_swapped.json" if swap else "duel4_exact.json")).write_text(json.dumps(info,indent=2))
    print(info,flush=True)
if __name__=="__main__":
    run("paper",run("val"))


