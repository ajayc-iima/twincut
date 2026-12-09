"""Apply both frozen local controls to every Table 3 structure and audit common predictions."""
import hashlib
import json
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import torch
from torch.nn import functional as F
from experiment import Cache, ROOT, make_model, atomic_json
from structure_prior_v2 import Prior

PAPER = ROOT.parents[1]/'work'/'paper_table3'
RESULTS = ROOT/'results'


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cache = Cache()
    rows = cache.rows('test')
    fp = np.load(PAPER/'fp.npy',mmap_mode='r')
    pool = np.load(PAPER/'pool.npy',mmap_mode='r')
    counts = np.load(PAPER/'counts.npy')
    existing = np.load(PAPER/'official_id.npy',mmap_mode='r')
    assert pool.shape == (len(rows),256)
    dual_path = ROOT/'references/dual_epoch6.pt'
    prior_path = ROOT/'runs/structure_prior_v2/best.pt'
    selected = json.loads((ROOT/'runs/structure_prior_v2/freeze.json').read_text())
    assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == selected['checkpoint_sha256']
    assert hashlib.sha256(dual_path.read_bytes()).hexdigest() == '5329009c2302265237dd0df8e9624d1635693abeb8d177720433d5e51d3bcbca'
    ckpt = torch.load(dual_path, map_location='cpu',weights_only=False)
    dual = make_model(ckpt['config']).eval()
    dual.load_state_dict(ckpt['model'])
    prior = Prior().eval()
    prior.load_state_dict(torch.load(prior_path,weights_only=True))
    # Sequential disk-backed embeddings let repeated spectra reuse candidates under modest RAM.
    embeddings = np.lib.format.open_memmap(PAPER/'dual_candidate_embeddings.npy',mode='w+',dtype='float32',
                                           shape=(len(fp),dual.width))
    priors = np.empty(len(fp),np.float32)
    for start in range(0,len(fp),512):
        packed = np.array(fp[start:start+512])
        priors[start:start+len(packed)] = prior(packed).numpy()
        active = np.flatnonzero(np.unpackbits(packed,axis=-1))
        count = np.bincount(active // 4096,minlength=len(packed))
        idx = torch.from_numpy((active % 4096).astype('int64'))
        offsets = torch.from_numpy(np.r_[0,count.cumsum()].astype('int64'))
        emb = dual.encode_candidate_bits(idx,offsets,(len(packed),))
        embeddings[start:start+len(packed)] = F.normalize(emb,dim=-1).numpy()
        if start % 65536 == 0:
            print('structures scored',start,flush=True)
    embeddings.flush()
    matrices = {name:np.full(pool.shape,-np.inf,np.float32) for name in ('dual_epoch6','structure_prior_v2')}
    scale = dual.log_scale.clamp(max=np.log(100.)).exp().item()
    for start in range(0,len(rows),32):
        ri = rows[start:start+32]
        ix = pool[start:start+len(ri)]
        valid = ix >= 0
        features = torch.from_numpy(cache.spectrum_features(ri,True))
        spectra = F.normalize(dual.spectrum(features),dim=-1).numpy()
        scores = np.einsum('bcd,bd->bc',embeddings[ix.clip(min=0)],spectra)*scale
        for name,values in zip(matrices,(scores,priors[ix]),strict=True):
            matrices[name][start:start+len(ri)] = np.where(valid,values,-np.inf)
    report = {}
    for name,score in matrices.items():
        # Compare every common exact string for a deterministic sample of spectra.
        errors = []
        with np.load(RESULTS/f'{name}_full_test.scores.npz') as old:
            assert np.array_equal(rows,old['rows'])
            old_scores = old['scores']
            for ix in np.random.default_rng(412).choice(len(rows),size=512,replace=False):
                row,q = rows[ix],cache.query_ids[rows[ix]]
                begin,end = cache.candidate_offsets[q:q+2]
                standard = cache.candidate_indices[begin:end]
                published = existing[pool[ix,:counts[ix]]]
                _,i,j = np.intersect1d(standard,published,return_indices=True)
                errors.extend(np.abs(old_scores[ix,i]-score[ix,j]).tolist())
        max_error = max(errors)
        report[name] = dict(compared=len(errors),max_absolute_difference=max_error,
                             mean_absolute_difference=float(np.mean(errors)))
        print(name,report[name],flush=True)
        if max_error > .005:
            raise ValueError(f'Shared-candidate score discrepancy: {max_error}')
        assert np.isfinite(score[pool>=0]).all() and np.isneginf(score[pool<0]).all()
        stage = PAPER/f'{name}.partial.npy'
        np.save(stage,score)
        stage.replace(PAPER/f'{name}.npy')
    atomic_json(RESULTS/'paper_control_score_audit.json',report)


if __name__ == '__main__':
    main()
