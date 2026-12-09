"""Predict fingerprints for one spectrum per structure from a fixed training-only sample."""
import csv
import os
from pathlib import Path
import numpy as np
import torch
from experiment import CACHE,Cache,ROOT
from mist_rerank import load_model,WORK

OUT = WORK/'round3/bitcal3'
SEED = 6199


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    cache=Cache()
    rows=cache.rows('train')
    keys=cache.inchikeys[cache.query_molecule_indices[cache.query_ids[rows]]]
    rng=np.random.default_rng(SEED)
    perm=rng.permutation(len(rows))
    _,index=np.unique(keys[perm],return_index=True)
    selected=np.sort(rows[rng.choice(perm[index],4000,replace=False)])
    assert len(np.unique(cache.inchikeys[cache.query_molecule_indices[cache.query_ids[selected]]]))==len(selected)
    part=WORK/'data/compact/msg/train/part_00000'
    fields=dict(form_vec='form_vec',ion_vec='ion_vec',intens='intens',types='peak_type',num_peaks='lengths',instruments='instruments')
    if not (part/'names.npy').exists():
        raise FileNotFoundError(f'Extract data/compact/msg/train from {WORK}/msg_compact.tar.gz')
    arrays={k:np.load(part/(v+'.npy'),mmap_mode='r') for k,v in fields.items()}
    with (CACHE/'metadata.tsv').open() as file:
        all_ids=[r['identifier'] for r in csv.DictReader(file,delimiter='\t')]
    names=np.load(part/'names.npy')
    lookup={s.split('_collision')[0]:i for i,s in enumerate(names)}
    ids=np.array([lookup[all_ids[j]] for j in selected])
    assert len(set(ids))==len(selected)
    sorted_indices=np.argsort(arrays['num_peaks'][ids],kind='stable')
    net=load_model()
    prob=np.empty((len(selected),4096),np.float32)
    with torch.inference_mode():
        for start in range(0,len(selected),48):
            pos=sorted_indices[start:start+48]
            order=ids[pos]
            length=int(arrays['num_peaks'][order].max())
            batch={}
            for k,arr in arrays.items():
                value=arr[order]
                if value.ndim>=2:
                    value=value[:,:length]
                batch[k]=torch.from_numpy(value).to(torch.float32 if k in ('form_vec','intens') else torch.long)
            predicted=net(batch)[0].numpy()
            assert np.isfinite(predicted).all()
            prob[pos]=predicted
            if start%480==0:
                print('training calibration inference',start,flush=True)
    path=OUT/'training_predictions.partial.npz'
    np.savez(path,rows=selected,predictions=prob)
    path.replace(OUT/'training_predictions.npz')


if __name__=='__main__':
    main()
