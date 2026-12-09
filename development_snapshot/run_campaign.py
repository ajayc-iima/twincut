"""Execute an explicit local experiment queue, stopping on the first failure.

Queue JSON: {"jobs": [{"name": "...", "command": ["python", ...]}, ...]}.
This runs the requested experiments; it does not schedule notifications or access
external accounts. Test-set commands still require frozen selection manifests.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    queue_path = Path(args.queue).resolve()
    queue = json.loads(queue_path.read_text())
    status_path = queue_path.with_suffix(".status.json")
    state = {"queue": str(queue_path), "completed": [], "active": None}
    for index, job in enumerate(queue["jobs"]):
        if index < args.start:
            continue
        state["active"] = {"index": index, "name": job["name"], "command": job["command"]}
        status_path.write_text(json.dumps(state, indent=2))
        print("START", job["name"], flush=True)
        started = time.monotonic()
        result = subprocess.run(job["command"], check=False)
        outcome = {"name": job["name"], "exit_code": result.returncode, "seconds": time.monotonic()-started}
        state["completed"].append(outcome)
        state["active"] = None
        state["failed"] = result.returncode != 0
        status_path.write_text(json.dumps(state, indent=2))
        print("FINISH", json.dumps(outcome), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
