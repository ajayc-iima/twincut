"""Post-freeze audit of feature availability and training-decoy exposure."""
import json
from pathlib import Path
import numpy as np
from experiment import Cache, ROOT, atomic_json
from structure_prior_v2 import RUN, RESULTS, CONFIG, candidates


def main():
    freeze = json.loads((RUN/'freeze.json').read_text())
    cache = Cache()
    rng = np.random.default_rng(CONFIG['seed'])
    seen = set()
    negatives = []
    for query in np.unique(cache.query_ids[cache.rows('train')]):
        ids, labels = candidates(cache,query)
        key = bytes(cache.inchikeys[ids[labels][0]])
        if len(ids) > 1 and key not in seen:
            seen.add(key)
            negatives.append(ids[~labels])
    exposed = np.zeros(len(cache.inchikeys), bool)
    for epoch in range(freeze['epoch']):
        for idx in rng.permutation(len(negatives)):
            pool = negatives[idx]
            chosen = rng.choice(pool,size=CONFIG['negatives'],replace=len(pool)<CONFIG['negatives'])
            exposed[chosen] = True
    # Deduplicate by 2D structure so equivalent SMILES count as exposure.
    exposed_keys = np.unique(cache.inchikeys[exposed])
    report = dict(checkpoint_sha256=freeze['checkpoint_sha256'],training_positive_structures=len(seen),
                  sampled_training_decoy_structures=len(exposed_keys),folds={},
                  inputs=['non-chiral Morgan fingerprint bits','number of active fingerprint bits'],
                  scores_invariant_to_order=True, uses_spectrum=False,
                  note='Training decoys come from the public training candidate lists. Exposure denotes a held-out positive appearing as a negative for a separate training query. This was audited after weights were frozen.')
    for fold in ('val','test'):
        rows = cache.rows(fold)
        keys = cache.inchikeys[cache.query_molecule_indices[cache.query_ids[rows]]]
        same = np.isin(keys,exposed_keys)
        unique = np.unique(keys)
        overlap = len(set(unique.tolist()) & seen)
        assert overlap == 0
        records = json.loads((RESULTS/f'structure_prior_v2_full_{fold}.json').read_text())['per_spectrum']
        assert np.array_equal([r['row'] for r in records],rows)
        hits = np.array([r['hit@1'] for r in records])
        report['folds'][fold] = dict(positive_structures=len(unique),train_positive_overlap=overlap,
            exposed_to_training_as_decoy_structures=int(np.isin(unique,exposed_keys).sum()),
            exposed_spectra=int(same.sum()), unexposed_spectra=int((~same).sum()),
            hit1_exposed=float(hits[same].mean()) if same.any() else None,
            hit1_unexposed=float(hits[~same].mean()) if (~same).any() else None)
    atomic_json(RESULTS/'structure_prior_v2_exposure_audit.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
