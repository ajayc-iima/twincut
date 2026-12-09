"""Structure-only Morgan bit DeepSets prior. Uses identifiers only to load fingerprints.

Train one example per distinct training 2D query structure with random formula-matched
decoys. Labels assign supervision, never features. Validation selects epoch on a fixed
spectrum sample. Freeze weights by digest before score generation on the test fold.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from experiment import Cache, ROOT, atomic_json, rank_metrics

RESULTS = ROOT / 'results'
RUN = ROOT / 'runs' / 'structure_prior_v2'
CONFIG = dict(seed=1707, width=64, epochs=8, batch=128, negatives=15, lr=.002,
              evaluation_epochs=[1,2,4,8], validation_rows=1536, dropout=.15)


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.bits = nn.EmbeddingBag(4096, CONFIG['width'], mode='sum', include_last_offset=True)
        self.head = nn.Sequential(nn.Linear(CONFIG['width'] + 1, 64), nn.SiLU(),
                                  nn.Dropout(CONFIG['dropout']), nn.Linear(64, 1))
        nn.init.normal_(self.bits.weight, std=.2)

    def forward(self, packed):
        # The same function scores any molecule regardless of its candidate list or position.
        flat = np.flatnonzero(np.unpackbits(packed, axis=1))
        counts = np.bincount(flat // 4096, minlength=len(packed))
        offsets = torch.from_numpy(np.r_[0, counts.cumsum()].astype(np.int64))
        value = self.bits(torch.from_numpy((flat % 4096).astype(np.int64)), offsets)
        cardinality = torch.from_numpy(counts.astype(np.float32)).unsqueeze(1)
        features = torch.cat([value / cardinality.clamp_min(1).sqrt(), cardinality.log1p() / 5], 1)
        return self.head(features).flatten()


def candidates(cache, query):
    start, end = cache.candidate_offsets[query:query+2]
    return cache.candidate_indices[start:end], cache.candidate_positive[start:end].astype(bool)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(cache, model, fold, selection=False):
    model.eval()
    rows = cache.rows(fold, CONFIG['validation_rows'] if selection else 0)
    query_ids = cache.query_ids[rows]
    queries, inverse = np.unique(query_ids, return_inverse=True)
    candidate_sets = [candidates(cache, q) for q in queries]
    all_ids, scatter = np.unique(np.concatenate([c[0] for c in candidate_sets]), return_inverse=True)
    unique_scores = np.empty(len(all_ids), np.float32)
    for i in range(0,len(all_ids),1024):
        packed = cache.fingerprints_packed[all_ids[i:i+1024]]
        unique_scores[i:i+len(packed)] = model(packed).numpy()
    # Fingerprint features must give identical scores regardless of where the structure appears.
    sample = cache.fingerprints_packed[all_ids[:32]]
    assert np.allclose(model(sample[::-1].copy()).numpy()[::-1], unique_scores[:len(sample)], atol=1e-5)
    all_scores = unique_scores[scatter]
    padded = np.full((len(queries),256), -np.inf, np.float32)
    labels = np.zeros_like(padded, dtype=bool)
    counts = np.empty(len(queries), np.int32)
    metrics = []
    start = 0
    for i,(ids,target) in enumerate(candidate_sets):
        n = len(ids)
        assert target.sum() == 1
        scores = all_scores[start:start+n]
        start += n
        counts[i] = n
        labels[i,:n] = target
        padded[i,:n] = scores
        metrics.append(dict(query=int(queries[i]), candidates=n,
                            prediction_molecule=int(ids[torch.from_numpy(scores).argsort(descending=True)[0]]),
                            **rank_metrics(scores,target)))
    records = [dict(row=int(row), **metrics[idx]) for row,idx in zip(rows,inverse)]
    summary = dict(fold=fold, spectra=len(rows), limit=CONFIG['validation_rows'] if selection else 0,
                   model='structure_prior_v2', shuffle_spectra=False)
    for key in ('hit@1','hit@5','hit@20','expected_tie_hit@1'):
        summary[key] = float(np.mean([r[key] for r in records]))
    if not selection:
        path = RESULTS / f'structure_prior_v2_full_{fold}.json'
        side = path.with_suffix('.scores.npz')
        digest = hash_file(RUN / 'best.pt')
        assert digest == json.loads((RUN/'freeze.json').read_text())['checkpoint_sha256']
        summary.update(checkpoint_sha256=digest, score_file=str(side))
        np.savez_compressed(side, rows=rows, query_ids=query_ids, fold=np.array(fold),
                            scores=padded[inverse], labels=labels[inverse], counts=counts[inverse])
        atomic_json(path, dict(summary=summary, per_spectrum=records))
    return summary


def train(cache):
    rng = np.random.default_rng(CONFIG['seed'])
    torch.manual_seed(CONFIG['seed'])
    model = Prior()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=.01)
    queries = np.unique(cache.query_ids[cache.rows('train')])
    unique_keys, positive_ids, negatives = set(), [], []
    for q in queries:
        ids, mask = candidates(cache,q)
        assert mask.sum() == 1
        positive = ids[mask][0]
        key = bytes(cache.inchikeys[positive])
        if key in unique_keys or len(ids) == 1:
            continue
        unique_keys.add(key)
        positive_ids.append(positive)
        negatives.append(ids[~mask])
    positive_ids = np.array(positive_ids)
    history = []
    best = -1
    for epoch in range(1,CONFIG['epochs']+1):
        model.train()
        perm = rng.permutation(len(positive_ids))
        losses = []
        for i in range(0,len(perm),CONFIG['batch']):
            indices = perm[i:i+CONFIG['batch']]
            matrix = np.empty((len(indices),CONFIG['negatives']+1), np.int32)
            matrix[:,0] = positive_ids[indices]
            for j,idx in enumerate(indices):
                matrix[j,1:] = rng.choice(negatives[idx],size=CONFIG['negatives'],replace=len(negatives[idx]) < CONFIG['negatives'])
            scores = model(cache.fingerprints_packed[matrix.ravel()]).reshape(matrix.shape)
            loss = nn.functional.cross_entropy(scores,torch.zeros(len(indices),dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        row = dict(epoch=epoch,loss=float(np.mean(losses)))
        if epoch in CONFIG['evaluation_epochs']:
            row['validation'] = evaluate(cache,model,'val',selection=True)
            val = row['validation']['expected_tie_hit@1']
            if val > best:
                best = val
                best_epoch = epoch
                torch.save(model.state_dict(),RUN/'best.pt')
        history.append(row)
        atomic_json(RUN/'history.json',history)
        print(json.dumps(row),flush=True)
    atomic_json(RUN/'freeze.json',dict(checkpoint_sha256=hash_file(RUN/'best.pt'),epoch=best_epoch,
                                       sample_expected_tie_hit1=best, config=CONFIG,
                                       training_structures=len(positive_ids),selection='validation only'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('train','val','test','all'))
    args = parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cache = Cache()
    if args.mode in ('all','train') and not (RUN/'freeze.json').exists():
        atomic_json(RUN/'config.json',CONFIG)
        train(cache)
    for fold in ('val','test'):
        if args.mode not in ('all',fold):
            continue
        assert hash_file(RUN/'best.pt') == json.loads((RUN/'freeze.json').read_text())['checkpoint_sha256']
        model = Prior()
        model.load_state_dict(torch.load(RUN/'best.pt', weights_only=True))
        print(json.dumps(evaluate(cache,model,fold)),flush=True)


if __name__ == '__main__':
    main()
