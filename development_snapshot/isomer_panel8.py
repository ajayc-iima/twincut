"""Validation stress test: the same panel of measured isomers for every spectrum of a formula."""
import csv
import json
from collections import defaultdict

import numpy as np
import xgboost as xgb
from chem_neighbors8 import features
from round8_evaluate import CACHE, ROOT, RESULTS, WORK


def main():
    with (CACHE / "metadata.tsv").open(encoding="utf8") as f:
        meta = [r for r in csv.DictReader(f,delimiter="\t") if r["fold"] == "val"]
    rows = np.flatnonzero(np.load(CACHE/"folds.npy") == 1)
    ids = np.load(CACHE/"query_molecule_indices.npy")[np.load(CACHE/"query_ids.npy")[rows]]
    keys = np.load(CACHE/"inchikeys.npy", mmap_mode="r")[ids]
    with np.load(WORK/"views8/val/inputs.npz") as f:
        order, extra = f["order"], f["additions"]
    base = np.load(WORK/"mist_v2_val_prob.npy",mmap_mode="r")
    view = np.load(WORK/"views8/val/view.npy",mmap_mode="r")
    fp = np.load(CACHE/"fingerprints_packed.npy",mmap_mode="r")
    model = xgb.Booster(params={"nthread":1})
    model.load_model(WORK/"density8/neighbors/model.ubj")
    groups = defaultdict(list)
    for i, row in enumerate(meta):
        if keys[i].decode() == row["inchikey"][:14]:
            groups[row["formula"]].append(i)
    hits, molecules, panel_sizes = [], [], []
    for ix in groups.values():
        ix = np.array(ix)
        panel, first, target = np.unique(keys[ix], return_index=True, return_inverse=True)
        if len(panel) < 2:
            continue
        packed = fp[ids[ix[first]]]
        x = np.unpackbits(packed,axis=1).astype("f")
        x /= np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)
        ordinary = base[order[ix]]
        ensemble = .5 * (ordinary + view[ix])
        prior = model.inplace_predict(features(packed))
        columns = []
        for scores in (np.broadcast_to(prior,(len(ix),len(panel))), ordinary@x.T, ensemble@x.T):
            tie = scores == scores.max(1,keepdims=True)
            columns.append(tie[np.arange(len(ix)),target] / tie.sum(1))
        hits.append(np.column_stack(columns))
        molecules.extend(keys[ix])
        panel_sizes.extend([len(panel)]*len(ix))
    hits = np.vstack(hits)
    _, group = np.unique(molecules, return_inverse=True)
    count = np.bincount(group)
    per_molecule = np.stack([np.bincount(group, weights=v) / count for v in hits.T], axis=1)
    uniform = np.bincount(group, weights=1 / np.array(panel_sizes)) / count
    np.testing.assert_allclose(per_molecule[:,0].mean(), uniform.mean(), atol=1e-10)
    rng = np.random.default_rng(834)
    boot = [np.mean((per_molecule[:,2]-per_molecule[:,1])[rng.integers(len(count),size=len(count))]) for _ in range(3000)]
    result = dict(fold="official validation only", metric="uniform-tie Hit@1",
                  candidate_protocol="Per formula share all distinct validation connectivity keys with matching metadata and at least two measured structures; each acquisition sees precisely the same panel.",
                  methods=["spectrum_blind_pool","mist_cosine","equal_weight_two_views_cosine"],
                  spectra=len(hits), molecules=len(count), formulas=int(round(uniform.sum())),
                  min_candidates=min(panel_sizes), max_candidates=max(panel_sizes),
                  spectrum_micro=hits.mean(0).tolist(), molecule_macro=per_molecule.mean(0).tolist(),
                  molecule_macro_uniform_chance=float(uniform.mean()), two_view_macro_difference_95=np.quantile(boot,[.025,.975]).tolist())
    (RESULTS/"round8_isomer_panel.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    main()
