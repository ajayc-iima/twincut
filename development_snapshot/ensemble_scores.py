"""Validation-selected two-model probability mixture; frozen before any test use.

This is an optional fusion control, not the proposed recurrent architecture.
Temperature choices minimise validation NLL, then five mixture weights are
compared by expected random-tie Hit@1. Test mode never fits parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from experiment import Cache, atomic_json, rank_metrics
import torch


def load_pair(paths):
    first, second = [np.load(path) for path in paths]
    for key in ("rows", "query_ids", "counts", "labels", "fold"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f"Component results differ in {key}")
    return first, second


def probabilities(scores, temperature):
    z = scores.astype(np.float64) / temperature
    z -= z.max(1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(1, keepdims=True)


def nll(scores, labels, temperature):
    z = scores.astype(np.float64) / temperature
    z -= z.max(1, keepdims=True)
    return float((np.log(np.exp(z).sum(1)) - np.max(np.where(labels, z, -np.inf), 1)).mean())


def quick_hit(scores, labels, valid):
    positive = np.max(np.where(labels, scores, -np.inf), axis=1)
    greater = ((scores > positive[:, None]) & valid).sum(1)
    equal = (scores == positive[:, None]) & valid
    tied = equal.sum(1)
    return float(np.mean(np.where(greater == 0, (equal & labels).sum(1) / tied, 0)))


def fit(args):
    path = Path(args.config)
    if path.exists():
        raise RuntimeError("Fusion configuration exists and cannot be overwritten")
    arrays = load_pair(args.scores)
    if str(arrays[0]["fold"]) != "val":
        raise ValueError("Fusion may only be fitted on validation scores")
    temperatures, calibration = [], []
    for array in arrays:
        grid = [{"temperature": t, "nll": nll(array["scores"], array["labels"], t)} for t in (.5, 1., 2., 4., 8.)]
        temperatures.append(min(grid, key=lambda x:x["nll"])["temperature"])
        calibration.append(grid)
    probs = [probabilities(a["scores"], t) for a,t in zip(arrays, temperatures)]
    valid = np.arange(256)[None, :] < arrays[0]["counts"][:, None]
    search = []
    for weight in (0., .25, .5, .75, 1.):
        combined = (weight * probs[0] + (1-weight) * probs[1]).astype(np.float32)
        search.append(dict(first_weight=weight, expected_tie_hit1=quick_hit(combined, arrays[0]["labels"], valid)))
    best = max(search, key=lambda x:x["expected_tie_hit1"])
    components = []
    for score_path in args.scores:
        report_path = Path(str(score_path).replace(".scores.npz", ".json"))
        summary = json.loads(report_path.read_text())["summary"]
        if summary.get("shuffle_spectra", False):
            raise ValueError("Fit fusion on the original validation spectra, not a stress-test transform")
        components.append({"score_file": str(Path(score_path).resolve()), "evaluation_summary": summary})
    record = dict(kind="probability_mixture", temperatures=temperatures, first_weight=best["first_weight"],
                  calibration=calibration, search=search, components=components,
                  selection_metric="validation expected random-tie Hit@1", test_used=False)
    atomic_json(path, record)
    print(json.dumps(record, indent=2))


def evaluate(args):
    arrays = load_pair(args.scores)
    config = json.loads(Path(args.config).read_text())
    fold = str(arrays[0]["fold"])
    component_reports = [json.loads(Path(str(p).replace(".scores.npz", ".json")).read_text())["summary"] for p in args.scores]
    shuffled = component_reports[0].get("shuffle_spectra", False)
    if any(c.get("shuffle_spectra", False) != shuffled for c in component_reports):
        raise ValueError("Fusion components use different input transformations")
    if fold == "test":
        if not args.selection:
            raise RuntimeError("Test fusion needs a selection manifest freezing this config hash")
        sha = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
        selection = json.loads(Path(args.selection).read_text())
        if sha not in selection.get("fusion_config_sha256", []):
            raise RuntimeError("Fusion settings were not frozen in the selection manifest")
        # Each component must be the same selected model used during validation.
        for path, component in zip(args.scores, config["components"]):
            result = json.loads(Path(str(path).replace(".scores.npz", ".json")).read_text())["summary"]
            expected = component["evaluation_summary"].get("checkpoint_sha256")
            if expected is None or expected != result.get("checkpoint_sha256"):
                raise ValueError("Missing or mismatched component checkpoint provenance")
    p = [probabilities(a["scores"], t) for a,t in zip(arrays, config["temperatures"])]
    w = config["first_weight"]
    scores = (w*p[0] + (1-w)*p[1]).astype(np.float32)
    cache = Cache()
    records = []
    for row, query, count, score, labels in zip(arrays[0]["rows"], arrays[0]["query_ids"], arrays[0]["counts"], scores, arrays[0]["labels"]):
        score, labels = score[:count], labels[:count]
        lo, hi = cache.candidate_offsets[query:query+2]
        ids = cache.candidate_indices[lo:hi]
        prediction = int(torch.tensor(score).argsort(descending=True)[0])
        records.append(dict(row=int(row), query=int(query), candidates=int(count),
                            prediction_molecule=int(ids[prediction]), **rank_metrics(score, labels)))
    summary = dict(fold=fold, spectra=len(records), limit=0, fusion_config=str(Path(args.config).resolve()),
                   shuffle_spectra=shuffled,
                   metric_implementation="torchmetrics retrieval_hit_rate: float32 torch.argsort(descending=True)",
                   hit1_selection="settings frozen using validation only")
    for key in ("hit@1", "hit@5", "hit@20", "expected_tie_hit@1"):
        summary[key] = float(np.mean([r[key] for r in records]))
    atomic_json(args.output, dict(summary=summary, per_spectrum=records))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "evaluate"])
    parser.add_argument("--scores", nargs=2, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    parser.add_argument("--selection")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "fit":
        fit(args)
    else:
        if not args.output:
            parser.error("evaluate requires --output")
        evaluate(args)


if __name__ == "__main__":
    main()
