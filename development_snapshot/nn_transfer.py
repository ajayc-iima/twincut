"""Rank formula-matched candidates by transferable evidence from training spectral prototypes."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
import torch
from experiment import Cache, ROOT, rank_metrics, atomic_json

torch.set_num_threads(2)
RESULTS = ROOT / 'results'
CONFIG = RESULTS / 'nn_frozen.json'
OPTIONS = [(0.6, .08), (1.4, .08), (2.2, .12)]
WIDTH = .04
CHANNEL = 26000

def spectral_tokens(peaks):
    precursor = peaks[:, 0, 0, None]
    mz = peaks[:, 1:, 0]
    intensity = peaks[:, 1:, 1]
    good = (mz > 0) & (intensity > 0) & (mz < precursor - 1.5)
    r, c = np.where(good)
    weights = np.sqrt(intensity[r, c])
    mz = mz[r, c]
    channels, values = [], []
    for coord, offset, strength in ((mz, 0, 1.), (precursor[r, 0] - mz, CHANNEL, .75)):
        loc = np.clip(coord / WIDTH, 0, CHANNEL-2)
        low = loc.astype(np.int32)
        frac = loc - low
        channels.extend([offset+low, offset+low+1])
        values.extend([weights*strength*(1-frac), weights*strength*frac])
    matrix = sparse.csr_matrix((np.concatenate(values).astype('f'), (np.tile(r,4), np.concatenate(channels))), shape=(len(peaks),CHANNEL*2))
    matrix.eliminate_zeros()
    return matrix

def normalize(x):
    norms = np.maximum(1e-10, np.asarray(x.multiply(x).sum(axis=1)).ravel())**-.5
    return x.multiply(norms[:,None]).tocsr()

def load_library(data):
    rows = data.rows('train')
    ids = data.query_molecule_indices[data.query_ids[rows]]
    adduct = data.formula_features[rows,121].astype(np.int64)
    keys = ids.astype(np.int64)*2+adduct
    unique, representatives, group = np.unique(keys, return_index=True, return_inverse=True)
    pool = sparse.csr_matrix((len(unique), CHANNEL*2), dtype='f')
    for start in range(0,len(rows),2048):
        cut = slice(start,start+2048)
        x = normalize(spectral_tokens(data.peaks[rows[cut]]))
        reduce = sparse.csr_matrix((np.ones(x.shape[0], 'f'),(group[cut],np.arange(x.shape[0]))),shape=(len(unique),x.shape[0]))
        pool += reduce @ x
    counts = np.asarray((pool>0).sum(axis=0)).ravel()
    idf = (1+np.log((len(unique)+1)/(counts+1)))**.5
    idf = idf.astype('f')
    pool = normalize(pool.multiply(idf)).T.tocsr()
    forms = np.rint(np.expm1(5*data.formula_features[rows[representatives],:118])).astype('f')
    active = np.any(forms>0,axis=0)
    # H (index zero) and C (index five) have weight one.
    weight = np.ones(118,'f')*2
    weight[[0,5]] = 1
    return pool, idf, (forms*weight)[:,active], active, weight, unique//2

def score_fold(data, library, fold, options):
    pool,idf,forms,active,weight,library_ids = library
    rows = data.rows(fold)
    qids = data.query_ids[rows]
    labels = np.zeros((len(rows),256),bool)
    counts = np.zeros(len(rows),'i')
    scores = [np.full((len(rows),256), -np.inf, 'f') for _ in options]
    neighbors = np.empty((len(options),len(rows),32),'i')
    blend = np.empty(neighbors.shape,'f')
    form_sums = forms.sum(axis=1)
    for start in range(0,len(rows),48):
        block = slice(start,start+48)
        rr = rows[block]
        x = normalize(spectral_tokens(data.peaks[rr]).multiply(idf))
        spectral = (x @ pool).toarray()
        formula = np.rint(np.expm1(5*data.formula_features[rr,:118]))*weight
        distance = cdist(formula[:,active],forms,metric='cityblock').astype('f')
        distance += formula[:,~active].sum(1)[:,None]
        distance /= np.maximum(1, formula.sum(1)[:,None]+form_sums[None,:])
        for i,(alpha,temp) in enumerate(options):
            affinity = spectral - alpha*distance
            top = np.argpartition(affinity,-32,axis=1)[:,-32:]
            sim = np.take_along_axis(affinity,top,axis=1)
            w = np.exp((sim-sim.max(axis=1,keepdims=True))/temp)
            neighbors[i,block] = library_ids[top]
            blend[i,block] = w / w.sum(axis=1,keepdims=True)
    order = np.argsort(qids,kind='stable')
    grouped = np.split(order, np.flatnonzero(np.diff(qids[order]))+1)
    for positions in grouped:
        query = qids[positions[0]]
        lo,hi = data.candidate_offsets[query:query+2]
        ids = data.candidate_indices[lo:hi]
        labels[positions,:len(ids)] = data.candidate_positive[lo:hi]
        counts[positions] = len(ids)
        candidate_bits = np.unpackbits(data.fingerprints_packed[ids],axis=-1)
        sums = candidate_bits.sum(axis=1)
        for i in range(len(options)):
            near = neighbors[i,positions]
            uniq, inverse = np.unique(near, return_inverse=True)
            bits = np.unpackbits(data.fingerprints_packed[uniq],axis=-1)
            relevant = bits.any(axis=0)
            restricted = bits[:,relevant]
            predictions = np.einsum('ik,ikd->id',blend[i,positions],restricted[inverse.reshape(near.shape)], optimize=True)
            dot = predictions @ candidate_bits[:,relevant].T.astype('f')
            norm = np.sum(predictions**2,axis=1)
            scores[i][positions,:len(ids)] = 40*dot/np.maximum(norm[:,None]+sums-dot,1e-6)
    return rows,labels,counts,scores

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('fold',choices=['val','test'])
    fold = parser.parse_args().fold
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if fold == 'test':
        freeze=json.loads(CONFIG.read_text())
        assert freeze['source_sha256']==digest
        options=[freeze['selected']]
    else:
        options=OPTIONS
    start=time.monotonic()
    data=Cache()
    library=load_library(data)
    print('Prototype library ready',len(library[-1]),flush=True)
    rows,labels,counts,scores=score_fold(data,library,fold,options)
    search=[]
    for option,s in zip(options,scores):
        pos=s[labels]
        strict=(s>pos[:,None]).any(1)
        tie=(s==pos[:,None]).sum(1)
        search.append({'option':option,'expected_hit1':float(np.mean((~strict)/tie))})
    selected=int(np.argmax([m['expected_hit1'] for m in search]))
    s=scores[selected]
    if fold=='val':
        manifest=dict(selected=options[selected],validation_grid=search,source_sha256=digest)
        if CONFIG.exists():
            assert manifest['source_sha256']==json.loads(CONFIG.read_text())['source_sha256']
        atomic_json(CONFIG,manifest)
    stem=RESULTS/f'nn_transfer_full_{fold}'
    np.savez_compressed(stem.with_suffix('.scores.npz'),scores=s,labels=labels,counts=counts,rows=rows,query_ids=data.query_ids[rows],fold=np.array(fold))
    records=[]
    for i,row in enumerate(rows):
        q=int(data.query_ids[row])
        n=int(counts[i])
        sc=s[i,:n]
        best=int(torch.as_tensor(sc).argsort(descending=True)[0])
        pred=int(data.candidate_indices[data.candidate_offsets[q]+best])
        records.append(dict(row=int(row),query=q,candidates=n,prediction_molecule=pred,**rank_metrics(sc,labels[i,:n])))
    summary=dict(fold=fold,spectra=len(rows),limit=0,seconds=time.monotonic()-start,option=options[selected],checkpoint=str(CONFIG),checkpoint_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),shuffle_spectra=False,**{k:float(np.mean([r[k] for r in records])) for k in ('hit@1','hit@5','hit@20','expected_tie_hit@1')})
    atomic_json(stem.with_suffix('.json'),dict(summary=summary,per_spectrum=records))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    run()
