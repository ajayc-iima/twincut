"""Materialize the existing two-correction round-four scorer on both pools."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import csv
import json
import sys
import numpy as np
from gemini_prior4 import prepare
from round3_geometry import ROOT, WORK, CACHE, PAPER
from paper_quicksort import numpy124_argsort


def run(fold):
    results=ROOT/"results"
    phase="test" if fold=="paper" else "val"
    base,typicality,labels,counts=prepare(fold)
    prior_weights=json.loads((results/"gemini_prior4_freeze.json").read_text())["weights"]
    weight=json.loads((results/"duel4_freeze.json").read_text())["chosen"]
    assert weight!=0
    typicality *= np.where(counts<256,*prior_weights).astype("float32")[:,None]
    dest=WORK/"round6"/fold/"round4.npy"
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=dest.with_suffix(".partial.npy")
    output=np.lib.format.open_memmap(stage,"w+","float32",base.shape)
    output[:]=-np.inf
    if fold=="paper":
        pool=np.load(PAPER/"pool.npy")
        fp=np.load(PAPER/"fp.npy",mmap_mode="r")
    else:
        with np.load(results/"mist_v2_cosine_full_val.scores.npz") as d:
            q=d["query_ids"]
        offset=np.load(CACHE/"candidate_offsets.npy")
        ids=np.load(CACHE/"candidate_indices.npy",mmap_mode="r")
        fp=np.load(CACHE/"fingerprints_packed.npy",mmap_mode="r")
    p=np.load(WORK/f"mist_v2_{phase}_prob.npy",mmap_mode="r")
    names=np.load(WORK/f"data/compact/msg/{phase}/part_00000/names.npy")
    lookup={n.split("_collision")[0]:i for i,n in enumerate(names)}
    with (CACHE/"metadata.tsv").open(encoding="utf8") as h:
        order=[lookup[r["identifier"]] for r in csv.DictReader(h,delimiter="\t") if r["fold"]==phase]
    measures=[]
    for i,n in enumerate(counts):
        s=base[i,:n].copy()
        top=np.flatnonzero(s>=np.partition(s,max(0,n-12))[max(0,n-12)])
        mol=pool[i,top] if fold=="paper" else ids[offset[q[i]]+top]
        u,inv=np.unique(fp[mol],axis=0,return_inverse=True)
        x=np.unpackbits(u,axis=1)
        active=x.max(0)!=x.min(0)
        x=x[:,active].astype("f")
        pred=p[order[i],active]
        exclusive=x.sum(1)[:,None]-x@x.T
        wx=x*pred
        evidence=(wx.sum(1)[:,None]-wx@x.T+1.)/(exclusive+2.)
        s[top]+=weight*(evidence-evidence.T).mean(1)[inv]
        s+=typicality[i,:n]
        output[i,:n]=s
        if fold=="paper":
            ranked=numpy124_argsort(s.tolist())[::-1]
            t=s==s.max()
            measures.append([(t&labels[i,:n]).sum()/t.sum()]+[labels[i,ranked[:k]].any() for k in (1,5,20)])
    if fold=="paper":
        expected=json.loads((results/"duel4_combined.json").read_text())["duel"]
        actual=np.mean(measures,axis=0)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
        print("All four exact-paper metrics reproduced",actual.tolist(),flush=True)
    output.flush()
    del output
    stage.replace(dest)
    print(fold,dest,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
