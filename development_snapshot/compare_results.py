"""Paired molecule-cluster bootstrap of two complete evaluation result files."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--proposed", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    baseline = json.loads(Path(args.baseline).read_text())
    proposed = json.loads(Path(args.proposed).read_text())
    assert baseline["summary"]["fold"] == proposed["summary"]["fold"]
    first = sorted(baseline["per_spectrum"], key=lambda r:r["row"])
    second = sorted(proposed["per_spectrum"], key=lambda r:r["row"])
    assert [r["row"] for r in first] == [r["row"] for r in second]
    root = Path(__file__).resolve().parent
    cache = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(root.parents[1] / "work" / "massspecgym_data"))) / "cache"
    query_molecule = np.load(cache / "query_molecule_indices.npy", mmap_mode="r")
    keys = np.load(cache / "inchikeys.npy", mmap_mode="r")
    groups = keys[query_molecule[[r["query"] for r in first]]]
    _, inverse = np.unique(groups, return_inverse=True)
    count = np.bincount(inverse)
    difference = np.array([b["hit@1"]-a["hit@1"] for a,b in zip(first,second)])
    sums = np.bincount(inverse, weights=difference)
    rng = np.random.default_rng(20261117)
    distribution = np.empty(args.resamples)
    for i in range(args.resamples):
        sampled = rng.integers(0, len(count), len(count))
        distribution[i] = sums[sampled].sum() / count[sampled].sum()
    report = {"baseline": args.baseline, "proposed": args.proposed, "fold": baseline["summary"]["fold"],
              "spectra": len(first), "molecule_clusters": len(count), "difference_hit@1": float(difference.mean()),
              "paired_molecule_bootstrap_95_ci": np.quantile(distribution, [.025,.975]).tolist(),
              "resamples": args.resamples, "seed": 20261117,
              "limitation": "Interval is conditional on the supplied trained checkpoints; it does not capture all training-seed uncertainty."}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
