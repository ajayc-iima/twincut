"""Rank structures using a fingerprint metric conditioned on the covariance of the candidate list."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="2"
from pathlib import Path
import csv
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/"work"
CACHE=WORK/"massspecgym_data/cache"
PAPER=WORK/"paper_table3"
BASE=WORK/"round3"
CHANNELS=("whiten", "whiten_cos", "soft_jaccard", "binary_tanimoto")


def geometry(fp,prob):
    # Unique, sorted packed rows guarantee identical scores for identical fingerprints.
    unique, inverse=np.unique(fp,axis=0,return_inverse=True)
    binary=np.unpackbits(unique,axis=1).astype("float32")
    eps=1e-8
    intersections=prob@binary.T
    soft=intersections/(prob.sum(1)[:,None]+binary.sum(1)-intersections).clip(eps)
    b=(prob>=.18791084736585617).astype("float32")
    both=b@binary.T
    hard=both/(b.sum(1)[:,None]+binary.sum(1)-both).clip(1)
    freq=binary.mean(0)
    active=(freq>0)&(freq<1)
    if active.any():
        # Shrink low-variance dimensions to limit amplification of rare bits.
        freq=freq[active]
        scale=(.04+freq*(1-freq))**(-.25)
        x=(binary[:,active]-freq)*scale
        p=(prob[:,active]-freq)*scale
        gram=x@x.T
        ridge=max(1.,.65*np.trace(gram)/len(gram))
        system=gram.copy()
        system.flat[::len(gram)+1]+=ridge
        cf=cho_factor(system,check_finite=False)
        proj=cho_solve(cf,(p@x.T).T,check_finite=False).T
        norm=cho_solve(cf,gram,check_finite=False).diagonal().clip(0)
        distance=2*proj-norm
        cosine=proj/np.sqrt(norm+.015)
    else:
        distance=cosine=np.zeros_like(soft)
    return [a[:,inverse] for a in (distance,cosine,soft,hard)]


def run(fold):
    split="val" if fold=="val" else "test"
    rows=np.flatnonzero(np.load(CACHE/"folds.npy")==({"val":1,"test":2}[split]))
    prob=np.load(WORK/f"mist_v2_{split}_prob.npy",mmap_mode="r")
    names=np.load(WORK/f"data/compact/msg/{split}/part_00000/names.npy")
    lookup={s.split("_collision")[0]:i for i,s in enumerate(names)}
    with (CACHE/"metadata.tsv").open(encoding="utf8") as f:
        order=np.array([lookup[r["identifier"]] for r in csv.DictReader(f,delimiter="\t") if r["fold"]==split])
    assert len(np.unique(order))==len(rows)==len(prob)
    if fold=="paper":
        pool=np.load(PAPER/"pool.npy",mmap_mode="r")
        packed=np.load(PAPER/"fp.npy",mmap_mode="r")
    else:
        packed=np.load(CACHE/"fingerprints_packed.npy",mmap_mode="r")
        ids=np.load(CACHE/"candidate_indices.npy",mmap_mode="r")
        offsets=np.load(CACHE/"candidate_offsets.npy")
        qid=np.load(CACHE/"query_ids.npy")[rows]
        pool=np.full((len(rows),256),-1,"int32")
        for i,q in enumerate(qid):
            block=ids[offsets[q]:offsets[q+1]]
            pool[i,:len(block)]=block
    groups={}
    for i,row in enumerate(pool):
        groups.setdefault(row.tobytes(),[]).append(i)
    out=[np.full(pool.shape,-np.inf,dtype="float32") for _ in CHANNELS]
    for groupnum,indices in enumerate(groups.values()):
        mol=pool[indices[0]]
        mol=mol[mol>=0]
        scores=geometry(packed[mol],prob[order[indices]])
        for dest,s in zip(out,scores):
            assert np.isfinite(s).all()
            dest[indices,:len(mol)]=s
        if groupnum%1000==0:
            print(fold,groupnum,len(groups),flush=True)
    folder=BASE/fold
    folder.mkdir(exist_ok=True,parents=True)
    for name,arr in zip(CHANNELS,out):
        tmp=folder/(name+".tmp")
        with tmp.open("wb") as f:
            np.save(f,arr)
        tmp.replace(folder/(name+".npy"))

if __name__=="__main__":
    for fold in ("val","test","paper"):
        run(fold)
