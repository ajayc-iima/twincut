"""Compare local retrieval and exact Table 3 MIST (published binary cutoff and tie ordering)."""
import argparse
import csv
import json
import os
from pathlib import Path
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from experiment import Cache, CACHE, ROOT, atomic_json, rank_metrics
from paper_quicksort import numpy124_argsort
from collections import Counter
from collections import defaultdict, deque

WORK = ROOT.parents[1] / 'work'
PAPER = WORK / 'paper_table3'
RES = ROOT / 'results'
THRESHOLD = 0.18791084736585617

def official_ids(fold):
    with (CACHE/'metadata.tsv').open(encoding='utf8') as handle:
        return [r['identifier'] for r in csv.DictReader(handle,delimiter='\t') if r['fold']==fold]

def alignment(data):
    rows = data.rows('test')
    ids = official_ids('test')
    positions = {s:i for i,s in enumerate(ids)}
    assert len(positions)==len(rows)
    qids = data.query_ids[rows]
    need = np.zeros(len(data.fingerprints_packed),bool)
    for q in np.unique(qids):
        lo,hi = data.candidate_offsets[q:q+2]
        need[data.candidate_indices[lo:hi]] = True
    smiles = {}
    with (CACHE/'molecule_smiles.jsonl').open(encoding='utf8') as handle:
        for i,line in enumerate(handle):
            if need[i]: smiles[i]=json.loads(line)
    query_smiles=json.loads((CACHE/'query_smiles.json').read_text())
    truth_exact = 0
    with (PAPER/'queries.jsonl').open() as handle:
        for line in handle:
            obj=json.loads(line)
            truth_exact += obj['target_smiles']==query_smiles[qids[positions[obj['id']]]]
    perm=np.full((len(rows),256),-1,np.int16)
    exact_order=0
    bad=Counter()
    examples=[]
    seen=set()
    with (PAPER/'candidates_formula.jsonl').open() as handle:
        for line in handle:
            obj=json.loads(line)
            i=positions[obj['id']]
            assert i not in seen
            seen.add(i)
            q=qids[i]
            lo,hi=data.candidate_offsets[q:q+2]
            ours=[smiles[int(j)] for j in data.candidate_indices[lo:hi]]
            theirs=obj['candidates']
            exact_order+=ours==theirs
            if Counter(ours)!=Counter(theirs):
                bad['different_candidate_multiset']+=1
                if len(examples)<3: examples.append([obj['id'],len(ours),len(theirs),list((Counter(ours)-Counter(theirs)).elements())[:1],list((Counter(theirs)-Counter(ours)).elements())[:1]])
                continue
            mapping=defaultdict(deque)
            for j,s in enumerate(ours): mapping[s].append(j)
            perm[i,:len(theirs)]=[mapping[s].popleft() for s in theirs]
    info=dict(spectra=len(seen),same_target_smiles=truth_exact,identical_order=exact_order,differences=dict(bad),examples=examples)
    atomic_json(RES/'table3_pool_audit.json',info)
    print(info,flush=True)
    assert len(seen)==len(rows)
    if not bad and truth_exact==len(rows): np.save(PAPER/'alignment.npy',perm)

def get_binary(data,fold,source,pool_name):
    rows=data.rows(fold)
    if source=='paper':
        assert fold=='test'
        probabilities=np.load(PAPER/'probabilities.npy',mmap_mode='r')
        ids=np.load(PAPER/'query_ids.npy')
    else:
        probabilities=np.load(WORK/f'mist_v2_{fold}_prob.npy',mmap_mode='r')
        ids=np.load(WORK/'data/compact/msg'/fold/'part_00000/names.npy')
        ids=[s.split('_collision')[0] for s in ids]
    index={s:i for i,s in enumerate(ids)}
    assert len(index)==len(probabilities)==len(rows)
    reorder=np.array([index[s] for s in official_ids(fold)])
    s=np.full((len(rows),256),-np.inf,'f')
    counts=np.zeros(len(rows),'i')
    labels=np.zeros(s.shape,bool)
    groups=defaultdict(list)
    if pool_name=='exact':
        assert fold=='test'
        pool=np.load(PAPER/'pool.npy',mmap_mode='r')
        published_counts=np.load(PAPER/'counts.npy')
        published_labels=np.load(PAPER/'labels.npy')
        fp_store=np.load(PAPER/'fp.npy',mmap_mode='r')
        for i,n in enumerate(published_counts): groups[pool[i,:n].tobytes()].append(i)
    else:
        for i,q in enumerate(data.query_ids[rows]): groups[int(q)].append(i)
    for q,positions in groups.items():
        if pool_name=='exact':
            ids=np.frombuffer(q,dtype=np.int32)
            packed=fp_store[ids].view(np.uint64)
            labels[positions]=published_labels[positions]
        else:
            lo,hi=data.candidate_offsets[q:q+2]
            packed=data.fingerprints_packed[data.candidate_indices[lo:hi]].view(np.uint64)
            labels[positions,:len(packed)]=data.candidate_positive[lo:hi]
        candidate_norm=np.bitwise_count(packed).sum(axis=1,dtype=np.int32)
        for i in positions:
            b=np.packbits(probabilities[reorder[i]]>=THRESHOLD).view(np.uint64)
            intersection=np.bitwise_count(b&packed).sum(axis=1,dtype=np.int32)
            denom=np.bitwise_count(b).sum()+candidate_norm-intersection
            s[i,:len(packed)]=intersection/np.maximum(denom,1)
        counts[positions]=len(packed)
    return s,counts,labels

def report(data,fold,source,pool_name):
    rows=data.rows(fold)
    if source=='stack':
        with np.load(RES/f'stack_v2_full_{fold}.scores.npz') as file:
            assert np.array_equal(rows,file['rows'])
            s,counts,labels=(file[k] for k in ('scores','counts','labels'))
    else:
        s,counts,labels=get_binary(data,fold,source,pool_name)
    assert source!='stack' or pool_name=='official'
    records=[]
    for i,(r,n) in enumerate(zip(rows,counts)):
        sc=s[i,:n]
        y=labels[i,:n]
        official=rank_metrics(sc,y)
        idx=numpy124_argsort(sc.tolist())[::-1]
        hits={f'hit@{k}':float(y[idx[:k]].any()) for k in (1,5,20)}
        records.append(dict(row=int(r),query=int(data.query_ids[r]),candidates=int(n),**hits,
                            torch_hit1=official['hit@1'],expected_tie_hit1=official['expected_tie_hit@1']))
    summary={k:float(np.mean([r[k] for r in records])) for k in ('hit@1','hit@5','hit@20','torch_hit1','expected_tie_hit1')}
    summary.update(fold=fold,spectra=len(rows),posterior=source,threshold=None if source=='stack' else THRESHOLD,pool=pool_name,ordering='reverse NumPy 1.24 introsort')
    atomic_json(RES/f'table3_{"released" if source=="paper" else source}_{pool_name}_full_{fold}.json',dict(summary=summary,per_spectrum=records))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['align','paper','local','stack'])
    parser.add_argument('fold',nargs='?',default='test',choices=['val','test'])
    parser.add_argument('--pool',choices=['exact','official'],default='official')
    args=parser.parse_args()
    data=Cache()
    if args.action=='align': alignment(data)
    else: report(data,args.fold,args.action,args.pool)
