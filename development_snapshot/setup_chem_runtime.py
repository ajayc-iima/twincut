"""Isolated x64 RDKit runtime for an ARM64 Windows host; no system changes."""
from pathlib import Path
import sys
import zipfile
import json
import requests

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project / "outputs" / "plaksha_spectral_project"))
from download_data import download

root = project / "work" / "chem_python_x64"
root.mkdir(exist_ok=True)
archive = project / "work" / "python-3.12.10-embed-amd64.zip"
download("https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip", archive)
with zipfile.ZipFile(archive) as z:
    z.extractall(root)
(root / "python312._pth").write_text("python312.zip\n.\nLib/site-packages\nimport site\n")
site = root / "Lib" / "site-packages"
site.mkdir(parents=True, exist_ok=True)
records = []
for package, version in [("numpy", "2.2.6"), ("rdkit", "2026.9.2"), ("pillow", "12.0.0")]:
    response = requests.get(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30)
    response.raise_for_status()
    matches = [x for x in response.json()["urls"] if "cp312-cp312-win_amd64.whl" in x["filename"]]
    if len(matches) != 1:
        raise RuntimeError(f"No unique wheel for {package}: {matches}")
    item = matches[0]
    wheel = project / "work" / item["filename"]
    download(item["url"], wheel, item["size"], item["digests"]["sha256"])
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    records.append({"package": package, "version": version, "sha256": item["digests"]["sha256"]})
(root / "provenance.json").write_text(json.dumps(records, indent=2))
print("READY", root / "python.exe", flush=True)
