"""Re-score saved validation predictions with the exact official sort operation.

Earlier runs used torch.topk. This audit preserves their summaries and reports
whether that choice changed any scores on the actual saved predictions. It does
not retrain models, alter predictions, or read test spectra.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from experiment import Cache, atomic_json, rank_metrics

root = Path(__file__).resolve().parent
data = Cache()
torch.set_num_threads(1)
audits = []
for path in sorted((root / "results").glob("*.scores.npz")):
    report_path = path.with_name(path.name.replace(".scores.npz", ".json"))
    if not report_path.exists():
        continue
    old = json.loads(report_path.read_text())
    if "summary" not in old or old["summary"].get("metric_sort_audited"):
        continue
    arrays = np.load(path)
    if str(arrays["fold"]) != "val":
        raise ValueError("This pre-test audit only handles saved validation scores")
    if len(arrays["rows"]) != len(old["per_spectrum"]):
        raise ValueError("Score file and report row counts differ")
    old_summary = old["summary"].copy()
    records = []
    for row, query, count, scores, labels in zip(arrays["rows"], arrays["query_ids"], arrays["counts"], arrays["scores"], arrays["labels"]):
        scores, labels = scores[:count], labels[:count]
        first = int(torch.tensor(scores).argsort(descending=True)[0])
        lo, hi = data.candidate_offsets[query:query+2]
        ids = data.candidate_indices[lo:hi]
        records.append(dict(row=int(row), query=int(query), candidates=int(count),
                            prediction_molecule=int(ids[first]), **rank_metrics(scores, labels)))
    summary = old_summary.copy()
    for key in ("hit@1", "hit@5", "hit@20", "expected_tie_hit@1"):
        summary[key] = float(np.mean([r[key] for r in records]))
    summary["metric_implementation"] = "torchmetrics retrieval_hit_rate: float32 torch.argsort(descending=True)"
    summary["metric_sort_audited"] = True
    old_by_row = {r["row"]:r for r in old["per_spectrum"]}
    changed = sum(any(r[k] != old_by_row[r["row"]][k] for k in ("hit@1", "hit@5", "hit@20")) for r in records)
    archive = root / "results" / "metric_correction_archive"
    archive.mkdir(exist_ok=True)
    if changed:
        atomic_json(archive / report_path.name, old)
    atomic_json(report_path, dict(summary=summary, per_spectrum=records,
                                 metric_audit=dict(previous_summary=old_summary, changed_metric_rows=changed)))
    audits.append(dict(file=report_path.name, spectra=len(records), changed_metric_rows=changed,
                       old_hit1=old_summary["hit@1"], sorted_hit1=summary["hit@1"],
                       expected_tie_hit1=summary["expected_tie_hit@1"]))
atomic_json(root / "results" / "metric_sort_audit.json", dict(torch=torch.__version__,
            reference="https://raw.githubusercontent.com/Lightning-AI/torchmetrics/v1.4.0/src/torchmetrics/functional/retrieval/hit_rate.py",
            test_used=False, evaluations=audits))
print(json.dumps(audits, indent=2))
