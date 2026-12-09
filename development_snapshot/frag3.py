"""Candidate-specific MS/MS evidence using all connected fragments from <=2 cuts."""
import os
import sys
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/"work"
CACHE=Path(os.getenv("MASSSPECGYM_DATA_DIR",WORK/"massspecgym_data"))/"cache"
PAPER=WORK/"paper_table3"
RESULTS=ROOT/"results"
TABLE=Chem.GetPeriodicTable()
H=TABLE.GetMostCommonIsotopeMass(1)
ADDUCT=np.array([H,TABLE.GetMostCommonIsotopeMass(11)])-.00054858
NAMES=("frag3_ring","frag3_rare","frag3_precision")
RDLogger.DisableLog("rdApp.warning")


def cut_masses(smiles):
    """Each DFS-subtree boundary has a signature of crossing non-tree edges."""
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(smiles)
    n=mol.GetNumAtoms()
    adj=[[] for _ in range(n)]
    mass=np.empty(n)
    for atom in mol.GetAtoms():
        i=atom.GetIdx()
        z=atom.GetAtomicNum()
        isotope=atom.GetIsotope()
        mass[i]=(TABLE.GetMassForIsotope(z,isotope) if isotope else TABLE.GetMostCommonIsotopeMass(z))+H*atom.GetTotalNumHs()
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)
    order=[]
    seen=set()
    parent={}
    stop={}
    extra=[]
    def visit(i,p):
        seen.add(i)
        order.append(i)
        parent[i]=p
        for j in adj[i]:
            if j==p:
                continue
            if j not in seen:
                visit(j,i)
            elif j not in stop:
                extra.append((i,j))
        stop[i]=len(order)
    visit(0,-1)
    if len(order)!=n:
        return (np.empty(0),)*3 + (mass.sum(),)
    sig=[0]*n
    for k,(i,j) in enumerate(extra):
        sig[i]^=1<<k
        sig[j]^=1<<k
    for i in reversed(order[1:]):
        sig[parent[i]]^=sig[i]
    edge_groups=defaultdict(list)
    for a,i in enumerate(order[1:],1):
        edge_groups[sig[i]].append(a)
    cs=np.r_[0.,np.cumsum(mass[order])]
    total=cs[-1]
    stop=np.asarray([stop[i] for i in order])
    w=cs[stop]-cs[:-1]
    single=[]
    two=[]
    ring=[]
    for s,starts in edge_groups.items():
        starts=np.asarray(starts)
        if s==0:
            single.extend(w[starts]);single.extend(total-w[starts])
        elif s.bit_count()==1:
            # Cut this tree edge and its only crossing non-tree edge.
            ring.extend(w[starts]);ring.extend(total-w[starts])
        if len(starts)<2:
            continue
        a,b=np.triu_indices(len(starts),1)
        a,b=starts[a],starts[b]
        if s==0:
            # Two bridges yield three components. Outer ones already in single.
            two.extend(np.where(stop[b]<=stop[a],w[a]-w[b],total-w[a]-w[b]))
        else:
            # Two non-bridges with the same signature yield two components.
            part=np.where(stop[b]<=stop[a],w[a]-w[b],w[a]+w[b])
            ring.extend(part);ring.extend(total-part)
    return tuple(np.unique(np.round(np.asarray(v),5)) for v in (single,two,ring))+(total,)


def shifted(masses,offsets):
    return np.unique(np.round((masses[:,None]+H*np.array(offsets)).ravel(),5))


def nearest(masses,x):
    if not len(masses):
        return np.full(x.shape,np.inf)
    k=np.searchsorted(masses,x)
    return np.minimum(np.abs(masses[k.clip(0,len(masses)-1)]-x),np.abs(masses[(k-1).clip(0,len(masses)-1)]-x))


def process(fold):
    paper=fold=="paper"
    source="test" if paper else fold
    with np.load(RESULTS/f"mist_v2_cosine_full_{source}.scores.npz") as f:
        data={k:f[k] for k in f if k!="scores"}
        cos=np.load(PAPER/"mist_v2_cosine.npy") if paper else f["scores"]
    rows=data["rows"]
    if paper:
        counts=np.load(PAPER/"counts.npy")
        pool=np.load(PAPER/"pool.npy",mmap_mode="r")
    else:
        counts=data["counts"]
        allids=np.load(CACHE/"candidate_indices.npy",mmap_mode="r")
        off=np.load(CACHE/"candidate_offsets.npy",mmap_mode="r")
    records=[]
    for i,n in enumerate(counts):
        v=cos[i,:n]
        kth=max(0,n-16)
        cols=np.flatnonzero(v>=np.partition(v,kth)[kth])
        ids=pool[i,cols] if paper else allids[off[data["query_ids"][i]]+cols]
        records.extend(zip([i]*len(cols),cols,ids))
    spec,cols,ids=np.asarray(records,dtype=np.int32).T.copy()
    del records
    perm=np.argsort(ids,kind="stable")
    bounds=np.r_[0,np.flatnonzero(np.diff(ids[perm]))+1,len(perm)]
    unique=ids[perm[bounds[:-1]]]
    wanted=set(unique.tolist())
    with ((PAPER if paper else CACHE)/"molecule_smiles.jsonl").open(encoding="utf8") as f:
        smiles={i:json.loads(s) for i,s in enumerate(f) if i in wanted}
    peaks=np.load(CACHE/"peaks.npy",mmap_mode="r")[rows]
    sodium=np.load(CACHE/"formula_features.npy",mmap_mode="r")[rows,121].astype(int)
    precursor=peaks[:,0,0].astype(float)
    mz=peaks[:,1:,0].astype(float)
    intensity=peaks[:,1:,1]
    valid=(intensity>0)&(mz<precursor[:,None]-1.5)
    weights=np.sqrt(intensity)*valid
    weights/=np.maximum(weights.sum(1,keepdims=True),1e-9)
    x=mz-ADDUCT[sodium,None]
    scales=np.maximum(.0018,mz*9e-6)
    support=np.empty((len(spec),mz.shape[1]),np.uint8)
    ring_score=np.empty(len(spec),"f")
    regression=np.empty(len(spec),"f")
    print(fold,len(unique),len(spec),flush=True)
    for m,lo,hi in zip(unique,bounds[:-1],bounds[1:]):
        ix=perm[lo:hi]
        row=spec[ix]
        one,two,ring,parent=cut_masses(smiles[m])
        ion1=shifted(one,(-1,0,1))
        ion2=shifted(two,(-2,0,2))
        ionring=shifted(ring,(-2,0,2))
        q=x[row]
        tol=scales[row]
        e1=nearest(ion1,q)/tol
        e2=nearest(ion2,q)/tol
        er=nearest(ionring,q)/tol
        score=np.maximum.reduce((np.exp(-.5*e1**2),.7*np.exp(-.5*e2**2),.5*np.exp(-.5*er**2)))
        ring_score[ix]=(weights[row]*score).sum(1)
        # Complementary neutral losses cancel a constant precursor/product mass offset.
        offset=precursor[row]-ADDUCT[sodium[row]]-parent
        corrected=q-np.where(abs(offset)<.05,offset,0)[:,None]
        allions=np.unique(np.r_[ion1,ion2,ionring])
        err=np.minimum(np.minimum.reduce((e1,e2,er)),nearest(allions,corrected)/tol+.5)
        # Nearby competing fragment masses make any isolated match less informative.
        density=(np.searchsorted(allions,q+.6)-np.searchsorted(allions,q-.6))
        evidence=np.exp(-.5*(err/.75)**2)/np.sqrt(np.maximum(density,1))
        regression[ix]=(weights[row]*evidence).sum(1)
        support[ix]=np.rint(score*255).astype(np.uint8)
    bet=np.r_[0,np.flatnonzero(np.diff(spec))+1,len(spec)]
    rare=np.empty_like(ring_score)
    for i,(lo,hi) in enumerate(zip(bet[:-1],bet[1:])):
        s=support[lo:hi].astype("f")/255
        idf=np.log((1+len(s))/(1+s.sum(0)))
        rare[lo:hi]=s@(weights[i]*(1+idf))
    for name,feature in zip(NAMES,(ring_score,rare,regression)):
        out=np.where(np.arange(256)<counts[:,None],np.float32(0),np.float32(-np.inf))
        out[spec,cols]=feature
        dest=PAPER/(name+".npy") if paper else RESULTS/(name+f"_full_{fold}.scores.npz")
        tmp=dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            if paper: np.save(f,out)
            else: np.savez_compressed(f,scores=out,**data)
        tmp.replace(dest)
    print(fold,"complete",flush=True)

if __name__=="__main__":
    for fold in sys.argv[1:] or ["val","test","paper"]:
        process(fold)
