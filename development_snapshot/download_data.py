"""Download pinned official MassSpecGym v1.5 inputs and archive provenance."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import requests

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(ROOT.parents[1] / "work" / "massspecgym_data")))
PINNED_REVISION = "018a9542378725cf5620423f930608730c36dd8c"


def download(url, target, expected_size=None, expected_sha=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size):
        digest = hashlib.file_digest(target.open("rb"), "sha256").hexdigest()
        if expected_sha is None or digest == expected_sha:
            print("already verified", target.name, flush=True)
            return digest
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    start = 0
                with partial.open("ab" if start else "wb") as out:
                    last = time.monotonic()
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
                        if time.monotonic() - last > 15:
                            print(target.name, round(out.tell()/1e6, 1), "MB", flush=True)
                            last = time.monotonic()
            if expected_size and partial.stat().st_size != expected_size:
                raise ValueError("Downloaded size differs from pinned metadata")
            digest = hashlib.file_digest(partial.open("rb"), "sha256").hexdigest()
            if expected_sha and digest != expected_sha:
                raise ValueError("Downloaded SHA256 differs from pinned metadata")
            partial.replace(target)
            print("downloaded", target.name, target.stat().st_size, digest, flush=True)
            return digest
        except (requests.RequestException, OSError) as exc:
            print("retry", attempt + 1, type(exc).__name__, flush=True)
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Download failed: {target.name}")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / "download_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        revision = PINNED_REVISION
        tree = requests.get(f"https://huggingface.co/api/datasets/roman-bushuiev/MassSpecGym/tree/{revision}?recursive=true&limit=1000", timeout=30)
        tree.raise_for_status()
        paths = ["data/MassSpecGym1.5.tsv", "data/molecules/MassSpecGym1.5_retrieval_candidates_formula.json"]
        manifest = {"repository": "roman-bushuiev/MassSpecGym", "revision": revision,
                    "files": [x for x in tree.json() if x["path"] in paths]}
        assert len(manifest["files"]) == 2
        manifest_path.write_text(json.dumps(manifest, indent=2))
    if manifest["revision"] != PINNED_REVISION:
        raise ValueError("Data revision differs from this experiment's pinned revision")
    required_bytes = sum(item["size"] for item in manifest["files"] if not (DATA / Path(item["path"]).name).exists())
    if required_bytes and shutil.disk_usage(DATA).free < required_bytes + 100_000_000:
        raise RuntimeError("Insufficient free space for input downloads; feature preparation requires additional space")
    for item in manifest["files"]:
        url = f'https://huggingface.co/datasets/{manifest["repository"]}/resolve/{manifest["revision"]}/{item["path"]}'
        digest = download(url, DATA / Path(item["path"]).name, item["size"], item.get("lfs", {}).get("oid"))
        item["verified_sha256"] = digest
    manifest_path.write_text(json.dumps(manifest, indent=2))
    provenance = ROOT / "results" / "data_provenance.json"
    provenance.parent.mkdir(exist_ok=True)
    provenance.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
