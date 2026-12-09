"""Experimental spectral analogue retrieval using one-to-one aligned peak pairs."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='2'
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from numba import njit
from nn_transfer import Cache, ROOT, load_library, normalize, spectral_tokens
from experiment import rank_metrics, atomic_json

WORK=ROOT.parents[1]/'work'
R6=WORK/'round6'
FREEZE=ROOT/'results/analog6_freeze.json'
SHORTLIST=72
MAX_REPLICATES=8
KEEP=24

@njit
def alignment(m1,a1,n1,p1,m2,a2,n2,p2):
    # Match fragment ions directly or after shifting by precursor mass difference.
    shift=p2-p1
    weights=np.empty(n1*4,np.float32)
    left=np.empty(n1*4,np.int32)
    right=np.empty(n1*4,np.int32)
    total=0
    for channel in range(2):
        if channel==1 and abs(shift)<.025:
            continue
        offset=0.0 if channel==0 else shift
        start=0
        for i in range(n1):
            mass=m1[i]+offset
            tol=max(.009, mass*.000020)
            while start<n2 and m2[start]<mass-tol:
                start+=1
            # Select only the best fragment of the other spectrum within tolerance.
            best_weight=0.0
            best=-1
            j=start
            while j<n2 and m2[j]<=mass+tol:
                d=abs(m2[j]-mass)/tol
                weight=a1[i]*a2[j]*(1-.22*d)
                if channel==1:
                    weight*=.88
                if weight>best_weight:
                    best_weight=weight
                    best=j
                j+=1
            if best>=0:
                left[total]=i
                right[total]=best
                weights[total]=best_weight
                total+=1
    if not total:
        return 0.
    sorted_edges=np.argsort(weights[:total])
    used1=np.zeros(n1,np.uint8)
    used2=np.zeros(n2,np.uint8)
    cosine=0.
    count=0
    for k in range(total-1,-1,-1):
        e=sorted_edges[k]
        i,j=left[e],right[e]
        if not used1[i] and not used2[j]:
            used1[i]=1
            used2[j]=1
            cosine+=weights[e]
            count+=1
    # Penalize matches explained by only one or two coincidental ions.
    return cosine*(1.-.32/(1.+.45*(count-1)))

@njit
def score_measured(rows, shortlist, group_rows, lengths, mass, amp, npeak, precursor):
    aligned=np.zeros(shortlist.shape,np.float32)
    for i in range(len(rows)):
        q=rows[i]
        for j in range(shortlist.shape[1]):
            g=shortlist[i,j]
            first=0.
            second=0.
            for member in range(lengths[g]):
                r=group_rows[g,member]
                value=alignment(mass[q],amp[q],npeak[q],precursor[q],mass[r],amp[r],npeak[r],precursor[r])
                if value>first:
                    second=first
                    first=value
                elif value>second:
                    second=value
            aligned[i,j]=first if lengths[g]==1 else .88*first+.12*second
    return aligned

def measured_spectra(data):
    mass=np.empty((len(data.peaks),60),'f')
    amp=np.empty_like(mass)
    npeak=np.empty(len(mass),'i')
    precursor=np.array(data.peaks[:,0,0])
    for start in range(0,len(mass),2000):
        sl=slice(start,start+2000)
        raw=data.peaks[sl,1:]
        valid=(raw[:,:,0]>0)&(raw[:,:,0]<precursor[sl,None]-1.5)&(raw[:,:,1]>0)
        mz=np.where(valid,raw[:,:,0],1e5)
        order=np.argsort(mz,axis=1)
        mass[sl]=np.take_along_axis(mz,order,axis=1)
        scaled=np.where(valid, np.sqrt(raw[:,:,1].clip(0)),0)
        scaled/=np.maximum(1e-10,np.linalg.norm(scaled,axis=1,keepdims=True))
        amp[sl]=np.take_along_axis(scaled,order,axis=1)
        npeak[sl]=valid.sum(1)
    train=data.rows('train')
    ids=data.query_molecule_indices[data.query_ids[train]]
    keys=ids.astype('int64')*2+data.formula_features[train,121].astype('int')
    order=np.lexsort((train,npeak[train],keys))
    groups=np.split(train[order],np.flatnonzero(np.diff(keys[order]))+1)
    group_ids=np.full((len(groups),MAX_REPLICATES),-1,'i')
    lengths=np.zeros(len(groups),'i')
    for i,g in enumerate(groups):
        if len(g)>MAX_REPLICATES:
            g=g[np.linspace(0,len(g)-1,MAX_REPLICATES).round().astype(int)]
        group_ids[i,:len(g)]=g
        lengths[i]=len(g)
    return group_ids,lengths,mass,amp,npeak,precursor

def find_neighbors(data,library,tiles,rows):
    pool,idf,forms,active,element_weight,ids=library
    picked=np.empty((len(rows),KEEP),'i')
    weights=np.empty_like(picked,dtype='f')
    same=data.formula_features[tiles[0][:,0],121]
    assert np.array_equal(ids,data.query_molecule_indices[data.query_ids[tiles[0][:,0]]])
    sums=forms.sum(axis=1)
    for start in range(0,len(rows),48):
        sl=slice(start,start+48)
        rr=rows[sl]
        vec=normalize(spectral_tokens(data.peaks[rr]).multiply(idf))
        coarse=(vec@pool).toarray()
        form=np.rint(np.expm1(5*data.formula_features[rr,:118]))*element_weight
        dist=cdist(form[:,active],forms,metric='cityblock').astype('f')
        dist+=form[:,~active].sum(1)[:,None]
        dist/=np.maximum(1,form.sum(1)[:,None]+sums[None,:])
        rough=coarse-.8*dist
        top=np.argpartition(rough,-SHORTLIST,axis=1)[:,-SHORTLIST:]
        aligned=score_measured(rr,top,*tiles)
        chem=np.take_along_axis(dist,top,axis=1)
        raw=np.take_along_axis(coarse,top,axis=1)
        affinity=aligned+.18*raw-.67*chem+.025*(same[top]==data.formula_features[rr,121,None])
        use=np.argpartition(affinity,-KEEP,axis=1)[:,-KEEP:]
        values=np.take_along_axis(affinity,use,axis=1)
        picked[sl]=ids[np.take_along_axis(top,use,axis=1)]
        p=np.exp((values-values.max(1,keepdims=True))/.065)
        weights[sl]=p/p.sum(1,keepdims=True)
        if start%2400==0: print('Aligned spectra',start,'/',len(rows),flush=True)
    return picked,weights

def candidate_scores(data,split,rows,picked,weights):
    # Training compound frequencies upweight diagnostic rare substructures.
    known=np.unique(data.query_molecule_indices[data.query_ids[data.rows('train')]])
    positives=np.unpackbits(data.fingerprints_packed[known],axis=1).sum(0)
    idf=(1+np.log((len(known)+1)/(1+positives)))**.65
    labels=np.zeros((len(rows),256),bool)
    scores=np.full(labels.shape,-np.inf,'f')
    if split=='paper':
        rt=WORK/'paper_table3'
        pool=np.load(rt/'pool.npy',mmap_mode='r')
        labels=np.load(rt/'labels.npy')
        counts=np.load(rt/'counts.npy').astype('i')
        fplib=np.load(rt/'fp.npy',mmap_mode='r')
    else:
        qids=data.query_ids[rows]
        offsets=data.candidate_offsets[qids]
        counts=(data.candidate_offsets[qids+1]-offsets).astype('i')
        fplib=data.fingerprints_packed
    for i,n in enumerate(counts):
        if split=='paper':
            ids=pool[i,:n]
        else:
            off=offsets[i]
            ids=data.candidate_indices[off:off+n]
            labels[i,:n]=data.candidate_positive[off:off+n]
        nb=np.unpackbits(data.fingerprints_packed[picked[i]],axis=1)
        bits=np.any(nb,axis=0)
        fp=np.unpackbits(fplib[ids],axis=1)
        csize=np.einsum('ij,j->i',fp,idf)
        nw=(nb[:,bits]*idf[bits]).astype('f')
        # Compute each candidate's similarity to each individual analogue.
        inter=fp[:,bits].T.astype('f').T @ nw.T
        sim=inter/np.maximum(1e-8,csize[:,None]+nw.sum(1)[None,:]-inter)
        # Fourth moment rewards a strong, spectrum-supported structural analogue.
        score=(np.maximum(sim,0)**4)@weights[i]
        scores[i,:n]=score**.25
    return scores,labels,counts

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['val','paper'])
    split=parser.parse_args().split
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if split=='val':
        frozen=dict(source_sha256=source,shortlist=SHORTLIST,replicate_cap=MAX_REPLICATES,
                    neighbors=KEEP,rule='one-to-one direct and shifted peaks; weighted fourth moment of train IDF structural Tanimoto')
        if FREEZE.exists(): assert json.loads(FREEZE.read_text()) == frozen
        else: atomic_json(FREEZE,frozen)
    else: assert json.loads(FREEZE.read_text())['source_sha256']==source
    data=Cache()
    rows=data.rows('val' if split=='val' else 'test')
    library=load_library(data)
    tiles=measured_spectra(data)
    picked,weights=find_neighbors(data,library,tiles,rows)
    dest=R6/split
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'analog_neighbors.npz',ids=picked,weights=weights)
    del tiles,library
    scores,labels,counts=candidate_scores(data,split,rows,picked,weights)
    np.save(dest/'analog.partial.npy',scores)
    (dest/'analog.partial.npy').replace(dest/'analog.npy')
    metrics=[rank_metrics(s[:n],y[:n]) for s,y,n in zip(scores,labels,counts)]
    summary={k:np.mean([m[k] for m in metrics]) for k in ('hit@1','expected_tie_hit@1','hit@5','hit@20')}
    summary.update(split=split,spectra=len(rows),source_sha256=source)
    atomic_json(ROOT/'results'/f'analog6_{split}.json',summary)
    print(summary,flush=True)
if __name__=='__main__': main()
