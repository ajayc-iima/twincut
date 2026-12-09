"""Record selected checkpoint hashes before held-out evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--validation-results", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--fusion-configs", nargs="*", default=[])
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise RuntimeError("Selection manifest exists; it must not be overwritten after test evaluation")
    validation = []
    for item in args.validation_results:
        report = json.loads(Path(item).read_text())
        if report["summary"]["fold"] != "val" or report["summary"]["limit"] != 0:
            raise ValueError("Freeze requires full-validation result files, not test or subset results")
        validation.append({"path": str(Path(item).resolve()), "summary": report["summary"]})
    checkpoints = []
    for item in args.checkpoints:
        path = Path(item).resolve()
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if not any(v["summary"].get("checkpoint_sha256") == sha for v in validation):
            raise ValueError(f"No full-validation result with matching checkpoint provenance: {path}")
        checkpoints.append({"path": str(path), "sha256": sha})
    fusion = []
    for item in args.fusion_configs:
        path = Path(item).resolve()
        settings = json.loads(path.read_text())
        if settings.get("test_used") is not False:
            raise ValueError("Fusion settings must be selected without test results")
        for component in settings["components"]:
            if component["evaluation_summary"].get("checkpoint_sha256") not in [c["sha256"] for c in checkpoints]:
                raise ValueError("Fusion component must also be a frozen checkpoint")
        fusion.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    record = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "rationale": args.rationale,
              "checkpoint_sha256": [item["sha256"] for item in checkpoints],
              "checkpoints": checkpoints, "full_validation": validation,
              "fusion_configs": fusion, "fusion_config_sha256": [f["sha256"] for f in fusion],
              "test_results_used_for_selection": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
