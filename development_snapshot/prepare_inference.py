"""Convert a supplied spectrum and candidate SMILES to model inputs using RDKit.

Run in the chemistry environment. This script needs no target molecule label.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors


def build_inputs(sample):
    mz = np.asarray(sample["mzs"], dtype=np.float64)
    intensity = np.asarray(sample["intensities"], dtype=np.float64)
    if mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError("Supply equal-length finite one-dimensional mz/intensity arrays")
    if (intensity < 0).any():
        raise ValueError("Intensities must be nonnegative")
    keep = (mz >= 10) & (mz <= 1000)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz) or intensity.max() <= 0:
        raise ValueError("At least one positive-intensity peak between m/z 10 and 1000 is required")
    intensity /= intensity.max()
    precursor = float(sample["precursor_mz"])
    parent_mass = float(sample["parent_mass"])
    if not np.isfinite([precursor, parent_mass]).all() or min(precursor, parent_mass) <= 0:
        raise ValueError("Positive precursor_mz and neutral parent_mass are required")
    binned = np.zeros(2002, dtype=np.float32)
    np.add.at(binned[:1001], np.clip(np.floor(mz).astype(int), 0, 1000), np.sqrt(intensity))
    difference = precursor - mz
    valid = (difference >= 0) & (difference <= 1000)
    np.add.at(binned[1001:], np.floor(difference[valid]).astype(int), np.sqrt(intensity[valid]))
    binned /= np.linalg.norm(binned)
    if len(mz) > 60:
        selected = np.argsort(intensity)[-60:]
        selected.sort()
        mz, intensity = mz[selected], intensity[selected]
    peaks = np.zeros((61, 2), dtype=np.float32)
    peaks[0] = (precursor, 1.1)
    peaks[1:len(mz)+1] = np.stack((mz, intensity), axis=-1)
    formula = sample["formula"]
    terms = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if "".join(a+n for a,n in terms) != formula:
        raise ValueError("Use a plain elemental molecular formula, as in C13H22N4O3S")
    lookup = {Chem.GetPeriodicTable().GetElementSymbol(i):i-1 for i in range(1, 119)}
    metadata = np.zeros(126, dtype=np.float32)
    atoms = 0
    for atom, count in terms:
        count = int(count or "1")
        if atom not in lookup or count < 1:
            raise ValueError("Invalid element or count in formula")
        atoms += count
        metadata[lookup[atom]] = np.log1p(count) / 5
    metadata[118:124] = [np.log1p(atoms)/5, parent_mass/1000, precursor/1000,
                         float(sample["adduct"] == "[M+Na]+"),
                         float(sample.get("instrument_type") == "Orbitrap"),
                         float(sample.get("instrument_type") == "QTOF")]
    if sample["adduct"] not in ("[M+H]+", "[M+Na]+"):
        raise ValueError("This trained model supports the benchmark's proton/sodium adducts")
    energy = sample.get("collision_energy")
    if energy not in (None, ""):
        energy = float(energy)
        if not np.isfinite(energy):
            raise ValueError("Collision energy must be finite or omitted")
        metadata[124:126] = [min(energy, 200)/100, 1]
    smiles = sample["candidate_smiles"]
    if not 1 <= len(smiles) <= 256:
        raise ValueError("Supply 1 to 256 formula-matched candidates")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    fingerprints, keys = [], []
    for string in smiles:
        molecule = Chem.MolFromSmiles(string)
        if molecule is None:
            raise ValueError("Invalid candidate SMILES")
        if rdMolDescriptors.CalcMolFormula(molecule) != formula:
            raise ValueError("Candidate molecular formula differs from the supplied formula")
        fingerprints.append(generator.GetFingerprintAsNumPy(molecule))
        keys.append(Chem.MolToInchiKey(molecule)[:14])
    return dict(peaks=peaks, binned=binned, metadata=metadata,
                fingerprints=np.stack(fingerprints), smiles=np.asarray(smiles), inchikeys=np.asarray(keys))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    values = build_inputs(json.loads(source.read_text()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **values, input_sha256=np.array(hashlib.sha256(source.read_bytes()).hexdigest()))
    print(json.dumps({"output": str(output), "candidates": len(values["smiles"]), "target_label_required": False}))


if __name__ == "__main__":
    main()
