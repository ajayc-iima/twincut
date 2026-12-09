"""Train-only regularized fingerprint calibration for candidate retrieval.

4000 unique train structures. Choose one of three fixed scoring forms on an
800-structure inner holdout, then refit Platt parameters to all 4000. The same
frozen transform scores public validation, test, and published Table 3 pools.
"""
import csv
import hashlib
import json
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from experiment import CACHE,Cache,ROOT,atomic_json
from bitcal3_train_predictions import OUT,WORK

FORMS=('weighted_cosine','weighted_candidate_odds','weighted_smoothed_odds')
SEED=6214
RESULTS=ROOT/'results'
FLOOR=1e-6


def fit(p,y):
    # Fit independent 2-parameter logistic curves by penalized Newton updates.
    # Weakly identified bits inherit the common identity transform.
    y=y.astype('float32')
    freq=(y.sum(0)+.5)/(len(y)+1)
    a=np.empty(y.shape[1],np.float32)
    b=np.empty_like(a)
    reliability=np.empty_like(a)
    for start in range(0,len(a),128):
        sl=slice(start,start+128)
        x=logit(np.clip(p[:,sl],FLOOR,1-FLOOR))
        targets=y[:,sl]
        slope=np.ones(x.shape[1],np.float32)
        bias=np.zeros_like(slope)
        for epoch in range(15):
            prob=expit(slope*x+bias)
            diff=prob-targets
            w=prob*(1-prob)
            h11=(w*x*x).sum(0)+16
            h12=(w*x).sum(0)
            h22=w.sum(0)+8
            g1=(x*diff).sum(0)+16*(slope-1)
            g2=diff.sum(0)+8*bias
            det=h11*h22-h12**2
            da=(h22*g1-h12*g2)/det
            db=(h11*g2-h12*g1)/det
            # Safeguard Newton updates on nearly separated rare bits.
            step=np.minimum(1.,.35/np.maximum(np.abs(da),1e-8))
            step=np.minimum(step,1./np.maximum(np.abs(db),1e-8))
            slope=np.clip(slope-step*da,.2,4)
            bias=np.clip(bias-step*db,-6,6)
        a[sl],b[sl]=slope,bias
        pred=expit(slope*x+bias).clip(FLOOR,1-FLOOR)
        loss=-(targets*np.log(pred)+(1-targets)*np.log1p(-pred)).mean(0)
        h=-freq[sl]*np.log(freq[sl])-(1-freq[sl])*np.log1p(-freq[sl])
        reliability[sl]=np.clip(1-loss/h,0,1)
    # Correlated substructure bits recur by construction. Count high-correlation
    # partners using training fingerprints only, downweight redundant evidence.
    yf=sparse.csr_matrix(y)
    redundancy=np.empty_like(a)
    ymean=y.mean(0)
    deviation=np.sqrt(ymean*(1-ymean))
    for start in range(0,len(a),128):
        sl=slice(start,start+128)
        joint=(yf[:,sl].T@yf).toarray()/len(y)
        corr=(joint-ymean[sl,None]*ymean[None,:])/np.maximum(deviation[sl,None]*deviation[None,:],FLOOR)
        effective_neighbors=((corr>.60)&(joint*len(y)>=8)).sum(1)
        redundancy[sl]=np.maximum(effective_neighbors,1)**-.5
    # Retain a shared floor for rare bits, whose per-bit estimates are noisy.
    weight=np.sqrt(.25+.75*reliability)*np.sqrt(redundancy)
    return dict(slope=a,bias=b,weight=weight.astype(np.float32),prior=freq)


def score_group(fp,p,params,forms):
    x=sparse.csr_matrix(fp)
    logits=logit(p.clip(FLOOR,1-FLOOR))*params['slope']+params['bias']
    weight=params['weight']
    score={}
    if 'weighted_cosine' in forms:
        prob=expit(logits)
        size=np.maximum(np.asarray(x@weight),FLOOR)
        norm=np.sqrt(np.maximum((prob*prob*weight).sum(1),FLOOR))
        score['weighted_cosine']=(x@(prob*weight).T).T/(np.sqrt(size)[None,:]*norm[:,None])
    for form,smoothing in (('weighted_candidate_odds',False),('weighted_smoothed_odds',True)):
        if form in forms:
            n=fp.shape[0]
            background=(fp.sum(0,dtype='float32')+.5)/(n+1)
            if smoothing:
                background=(n*background+16*params['prior'])/(n+16)
            score[form]=(x@((logits-logit(background))*weight).T).T
    return score


def select_and_freeze(cache):
    freeze=OUT/'freeze.json'
    if freeze.exists():
        raise FileExistsError(freeze)
    with np.load(OUT/'training_predictions.npz') as source:
        rows=source['rows']
        p=source['predictions']
    y=cache.target_batch(rows)
    assert (cache.folds[rows]==0).all()
    rng=np.random.default_rng(SEED)
    train,hold=np.split(rng.permutation(len(rows)),[3200])
    pars=fit(p[train],y[train])
    sums=dict.fromkeys(FORMS,0.)
    for i in hold:
        q=cache.query_ids[rows[i]]
        fp,target,_=cache.candidates(q)
        for form,sc in score_group(fp,p[i:i+1],pars,FORMS).items():
            top=sc[0]==sc[0].max()
            sums[form]+=np.any(top&target)/top.sum()
    means={k:float(v/len(hold)) for k,v in sums.items()}
    best=max(means,key=means.get)
    coefficients=OUT/'coefficients.npz'
    np.savez(coefficients,**fit(p,y))
    record=dict(selection=best,training_holdout_metrics=means,seed=SEED,
                calibration_input='4000 distinct training structures, 1 measured training spectrum each',
                training_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                coefficients_sha256=hashlib.sha256(coefficients.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                validation_fitting=False,test_fitting=False)
    atomic_json(freeze,record)
    atomic_json(RESULTS/'bitcal3_freeze.json',record)
    print('frozen',record,flush=True)


def infer(cache,protocol):
    fold='val' if protocol=='val' else 'test'
    p=np.load(WORK/f'mist_v2_{fold}_prob.npy',mmap_mode='r')
    names=np.load(WORK/f'data/compact/msg/{fold}/part_00000/names.npy')
    look={s.split('_collision')[0]:i for i,s in enumerate(names)}
    with (CACHE/'metadata.tsv').open() as h:
        reorder=np.array([look[r['identifier']] for r in csv.DictReader(h,delimiter='\t') if r['fold']==fold])
    rows=cache.rows(fold)
    assert len(rows)==len(reorder)==len(set(reorder))
    freeze=json.loads((OUT/'freeze.json').read_text())
    assert hashlib.sha256((OUT/'coefficients.npz').read_bytes()).hexdigest()==freeze['coefficients_sha256']
    with np.load(OUT/'coefficients.npz') as f:
        pars=dict(f)
    form=freeze['selection']
    paper=WORK/'paper_table3'
    groups={}
    if protocol=='paper':
        pool=np.load(paper/'pool.npy',mmap_mode='r')
        count=np.load(paper/'counts.npy')
        packed=np.load(paper/'fp.npy',mmap_mode='r')
        for i,ids in enumerate(pool):
            groups.setdefault(ids[:count[i]].tobytes(),[]).append(i)
    else:
        for i,q in enumerate(cache.query_ids[rows]):
            groups.setdefault(q,[]).append(i)
    out=np.full((len(rows),256),-np.inf,np.float32)
    for q,indices in groups.items():
        if protocol=='paper':
            fp=np.unpackbits(packed[pool[indices[0],:count[indices[0]]]],axis=1)
        else:
            fp=cache.candidates(q)[0]
        scores=score_group(fp,p[reorder[indices]],pars,[form])[form]
        assert np.isfinite(scores).all()
        out[indices,:len(fp)]=scores
    outdir=WORK/'round3'/protocol
    outdir.mkdir(exist_ok=True,parents=True)
    stage=outdir/'bitcal.partial.npy'
    np.save(stage,out)
    stage.replace(outdir/'bitcal.npy')
    print('ready',protocol,flush=True)
    if protocol=='val':
        real=np.load(RESULTS/'mist_v2_cosine_full_val.scores.npz')
        report={}
        for key,sc in [('bitcal',out),('mist_cosine',real['scores']),
                       ('mist_balanced',np.load(RESULTS/'mist_v2_balanced_full_val.scores.npz')['scores'])]:
            top=sc==sc.max(1,keepdims=True)
            report[key]=float(((top&real['labels']).any(1)/top.sum(1)).mean())
        atomic_json(RESULTS/'bitcal3_val_comparison.json',report)
        print(report,flush=True)


def main():
    cache=Cache()
    if not (OUT/'freeze.json').exists():
        select_and_freeze(cache)
    for dataset in ('val','test','paper'):
        infer(cache,dataset)


if __name__=='__main__':
    main()
