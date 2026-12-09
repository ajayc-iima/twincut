from pathlib import Path
import zipfile
import hashlib
import json

root = Path(__file__).resolve().parents[2] / "work"
runtime = root / "dml_python_x64"
runtime.mkdir(exist_ok=True)
with zipfile.ZipFile(root / "python-3.12.10-embed-amd64.zip") as z:
    z.extractall(runtime)
(runtime / "python312._pth").write_text("python312.zip\n.\nLib/site-packages\nimport site\n")
site = runtime / "Lib" / "site-packages"
site.mkdir(parents=True, exist_ok=True)
manifest = []
for wheel in (root / "dml_wheels").glob("*.whl"):
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    with wheel.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest.append({"wheel": wheel.name, "sha256": digest})
(runtime / "provenance.json").write_text(json.dumps(manifest, indent=2))
print("Extracted", len(manifest), "wheels into isolated DirectML runtime")
