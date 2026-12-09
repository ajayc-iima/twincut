"""Encode allowed formula-known inputs, without reading target structures."""
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(ROOT.parents[1] / "work" / "massspecgym_data"))) / "cache"
elements = [Chem.GetPeriodicTable().GetElementSymbol(i) for i in range(1, 119)]
lookup = {element: i for i, element in enumerate(elements)}
features = np.zeros((len(np.load(CACHE / "folds.npy", mmap_mode="r")), 126), dtype=np.float32)
with (CACHE / "metadata.tsv").open(encoding="utf8", newline="") as handle:
    for i, row in enumerate(csv.DictReader(handle, delimiter="\t")):
        atoms = 0
        for atom, count in re.findall(r"([A-Z][a-z]?)(\d*)", row["formula"]):
            count = int(count or "1")
            atoms += count
            features[i, lookup[atom]] = np.log1p(count) / 5
        features[i, 118] = np.log1p(atoms) / 5
        features[i, 119] = float(row["parent_mass"]) / 1000
        features[i, 120] = float(row["precursor_mz"]) / 1000
        features[i, 121] = float(row["adduct"] == "[M+Na]+")
        features[i, 122] = float(row["instrument_type"] == "Orbitrap")
        features[i, 123] = float(row["instrument_type"] == "QTOF")
        energy = row.get("collision_energy", "")
        if energy:
            features[i, 124] = min(float(energy), 200) / 100
            features[i, 125] = 1
np.save(CACHE / "formula_features.npy", features)
report = {"shape": list(features.shape), "elements": elements,
          "inputs": ["provided formula", "parent_mass", "precursor_mz", "adduct", "instrument_type", "collision_energy and missingness"],
          "no_structure_or_identity_inputs": True}
(CACHE / "formula_features_manifest.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"shape": list(features.shape), "unknown_elements": 0}), flush=True)
