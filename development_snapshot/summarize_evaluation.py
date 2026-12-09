"""Cluster-aware intervals and strata fixed by training-data quartiles."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from experiment import Cache, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    evaluation = json.loads(Path(args.evaluation).read_text())
    summary = evaluation["summary"]
    if summary["limit"] != 0:
        raise ValueError("This report requires the complete selected split")
    records = sorted(evaluation["per_spectrum"], key=lambda r:r["row"])
    data = Cache()
    rows = np.array([r["row"] for r in records])
    if not np.array_equal(rows, data.rows(summary["fold"])):
        raise ValueError("Result rows do not exactly cover the official split")
    queries = np.array([r["query"] for r in records])
    keys = data.inchikeys[data.query_molecule_indices[queries]]
    _, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse)
    metrics = ["hit@1", "hit@5", "hit@20", "expected_tie_hit@1"]
    values = np.array([[r[key] for key in metrics] for r in records])
    sums = np.stack([np.bincount(inverse, weights=values[:, j]) for j in range(len(metrics))], axis=1)
    distribution = np.empty((args.resamples, len(metrics)))
    rng = np.random.default_rng(20261117)
    for i in range(args.resamples):
        sample = rng.integers(0, len(counts), len(counts))
        distribution[i] = sums[sample].sum(0) / counts[sample].sum()
    intervals = {key: {"estimate": float(values[:,j].mean()),
                       "molecule_bootstrap_95_ci": np.quantile(distribution[:,j], [.025,.975]).tolist()}
                 for j,key in enumerate(metrics)}
    training = data.rows("train")
    candidate_counts = np.diff(data.candidate_offsets)
    features = {"candidate_count": (candidate_counts[data.query_ids[training]], candidate_counts[queries]),
                "retained_peak_count": ((data.peaks[training, 1:, 0] > 0).sum(1), (data.peaks[rows, 1:, 0] > 0).sum(1))}
    strata = {}
    for name, (training_values, evaluation_values) in features.items():
        cuts = np.unique(np.quantile(training_values, [.25,.5,.75]))
        bins = np.digitize(evaluation_values, cuts, right=True)
        groups = []
        for i in range(len(cuts)+1):
            mask = bins == i
            if mask.any():
                groups.append(dict(bin=i, spectra=int(mask.sum()),
                                   minimum=int(evaluation_values[mask].min()), maximum=int(evaluation_values[mask].max()),
                                   hit1=float(values[mask,0].mean()), expected_tie_hit1=float(values[mask,3].mean())))
        strata[name] = dict(unique_training_quartile_cuts=cuts.tolist(), groups=groups)
    report = dict(source=str(Path(args.evaluation).resolve()), fold=summary["fold"], spectra=len(rows),
                  molecule_clusters=len(counts), metrics=intervals, strata=strata,
                  expected_uniform_random_hit1=float(np.mean(1/candidate_counts[queries])),
                  resamples=args.resamples, seed=20261117,
                  limitation="Intervals condition on this checkpoint; repeated training-seed uncertainty is not included.")
    atomic_json(args.output, report)
    print(json.dumps({key:report[key] for key in ["fold", "spectra", "molecule_clusters", "metrics"]}, indent=2))


if __name__ == "__main__":
    main()
