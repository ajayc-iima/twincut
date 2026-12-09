"""Prepare complete official splits and compact RDKit features.

Run with the isolated x64 chemistry Python on Windows ARM64. No torch dependency.
The cache contains all splits; training code selects only rows with fold=train.
"""
import argparse
import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(ROOT.parents[1] / "work" / "massspecgym_data")))
CACHE = DATA / "cache"
RDLogger.DisableLog("rdApp.*")


def fingerprint_batch(batch):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    result = []
    for smiles in batch:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid released SMILES: {smiles}")
        fp = generator.GetFingerprintAsNumPy(mol)
        result.append((np.packbits(fp), Chem.MolToInchiKey(mol)[:14]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    marker = CACHE / "cache_manifest.json"
    if marker.exists():
        print("Complete cache already exists", marker, flush=True)
        return
    candidates = json.loads((DATA / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())
    query_smiles = list(candidates)
    query_lookup = {s: i for i, s in enumerate(query_smiles)}
    molecule_lookup = {}
    for query, values in candidates.items():
        molecule_lookup.setdefault(query, len(molecule_lookup))
        for s in values:
            molecule_lookup.setdefault(s, len(molecule_lookup))
    smiles = list(molecule_lookup)
    print("unique molecules", len(smiles), "candidate sets", len(query_smiles), flush=True)
    lengths = np.asarray([len(candidates[s]) for s in query_smiles], dtype=np.int32)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    flat = np.empty(offsets[-1], dtype=np.int32)
    for i, s in enumerate(query_smiles):
        flat[offsets[i]:offsets[i+1]] = [molecule_lookup[c] for c in candidates[s]]
    np.save(CACHE / "candidate_indices.npy", flat)
    np.save(CACHE / "candidate_offsets.npy", offsets)
    np.save(CACHE / "query_molecule_indices.npy", np.asarray([molecule_lookup[s] for s in query_smiles], dtype=np.int32))
    (CACHE / "query_smiles.json").write_text(json.dumps(query_smiles))
    with (CACHE / "molecule_smiles.jsonl").open("w", encoding="utf8") as out:
        for s in smiles:
            out.write(json.dumps(s) + "\n")
    del candidates

    fp_path, key_path = CACHE / "fingerprints_packed.npy", CACHE / "inchikeys.npy"
    fp_checkpoint = CACHE / "fingerprint_progress.json"
    progress = json.loads(fp_checkpoint.read_text()) if fp_checkpoint.exists() else {"completed": 0, "count": len(smiles)}
    assert progress["count"] == len(smiles)
    complete = progress["completed"]
    mode = "r+" if fp_path.exists() and key_path.exists() and complete else "w+"
    fps = np.lib.format.open_memmap(fp_path, mode=mode, dtype=np.uint8, shape=(len(smiles), 512))
    keys = np.lib.format.open_memmap(key_path, mode=mode, dtype="S14", shape=(len(smiles),))
    if mode == "w+":
        complete = 0
    batch_size = 512
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # Bound outstanding work to avoid duplicating the entire SMILES library.
        for window_start in range(complete, len(smiles), batch_size * args.workers * 4):
            batches = [smiles[i:min(i+batch_size, len(smiles))] for i in range(window_start, min(window_start+batch_size*args.workers*4, len(smiles)), batch_size)]
            for result in executor.map(fingerprint_batch, batches):
                n = len(result)
                fps[complete:complete+n] = np.stack([x[0] for x in result])
                keys[complete:complete+n] = [x[1] for x in result]
                complete += n
            fps.flush(); keys.flush()
            fp_checkpoint.write_text(json.dumps({"completed": complete, "count": len(smiles), "rdkit": rdBase.rdkitVersion}))
            print("fingerprints", complete, "/", len(smiles), "elapsed", round(time.monotonic()-started), "s", flush=True)
    positives = np.zeros(len(flat), dtype=bool)
    positive_counts = []
    for i, s in enumerate(query_smiles):
        lo, hi = offsets[i:i+2]
        positives[lo:hi] = keys[flat[lo:hi]] == keys[molecule_lookup[s]]
        positive_counts.append(int(positives[lo:hi].sum()))
    assert min(positive_counts) >= 1, "A query is missing its true molecular identity"
    np.save(CACHE / "candidate_positive.npy", positives)

    with (DATA / "MassSpecGym1.5.tsv").open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    peaks = np.lib.format.open_memmap(CACHE / "peaks.npy", mode="w+", dtype=np.float32, shape=(len(rows), 61, 2))
    bins = np.lib.format.open_memmap(CACHE / "binned.npy", mode="w+", dtype=np.float32, shape=(len(rows), 2002))
    query_ids = np.empty(len(rows), dtype=np.int32)
    folds = np.empty(len(rows), dtype=np.uint8)
    metadata_fields = [k for k in rows[0] if k not in ("mzs", "intensities")]
    identity_mismatches = Counter()
    computed_identities = {name: set() for name in ("train", "val", "test")}
    with (CACHE / "metadata.tsv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_fields, delimiter="\t")
        writer.writeheader()
        for i, row in enumerate(rows):
            mz = np.fromstring(row["mzs"], sep=",")
            intensity = np.fromstring(row["intensities"], sep=",")
            assert len(mz) == len(intensity)
            keep = (mz >= 10) & (mz <= 1000)
            mz, intensity = mz[keep], intensity[keep]
            assert len(mz) and intensity.max() > 0
            intensity = intensity / intensity.max()
            precursor = float(row["precursor_mz"])
            bins[i] = 0
            # Extra CPU-efficient baseline features, separate from peak model.
            mass_bin = np.clip(np.floor(mz).astype(int), 0, 1000)
            np.add.at(bins[i, :1001], mass_bin, np.sqrt(intensity))
            differences = precursor - mz
            valid_loss = (differences >= 0) & (differences <= 1000)
            loss_bin = np.floor(differences[valid_loss]).astype(int)
            np.add.at(bins[i, 1001:], loss_bin, np.sqrt(intensity[valid_loss]))
            norm = np.linalg.norm(bins[i])
            if norm > 0:
                bins[i] /= norm
            # Match the official select/top-N/normalise/prepend pipeline.
            if len(mz) > 60:
                selected = np.argsort(intensity)[-60:]
                selected.sort()
                mz, intensity = mz[selected], intensity[selected]
            peaks[i] = 0
            peaks[i, 0] = (precursor, 1.1)
            peaks[i, 1:len(mz)+1, 0] = mz
            peaks[i, 1:len(mz)+1, 1] = intensity
            query_ids[i] = query_lookup[row["smiles"]]
            folds[i] = {"train": 0, "val": 1, "test": 2}[row["fold"]]
            computed_key = keys[molecule_lookup[row["smiles"]]].decode()
            computed_identities[row["fold"]].add(computed_key)
            if computed_key != row["inchikey"][:14]:
                # Match the official loader: labels derive from structure via
                # MolToInChIKey, not the separately supplied metadata column.
                identity_mismatches[row["fold"]] += 1
            writer.writerow({k: row[k] for k in metadata_fields})
    peaks.flush(); bins.flush()
    np.save(CACHE / "query_ids.npy", query_ids)
    np.save(CACHE / "folds.npy", folds)
    identities = {name: {row["inchikey"][:14] for row in rows if row["fold"] == name} for name in ("train", "val", "test")}
    assert not (identities["train"] & identities["val"] or identities["train"] & identities["test"] or identities["val"] & identities["test"])
    assert not (computed_identities["train"] & computed_identities["val"] or computed_identities["train"] & computed_identities["test"] or computed_identities["val"] & computed_identities["test"])
    report = {"rows": len(rows), "fold_rows": dict(Counter(row["fold"] for row in rows)),
              "fold_molecules": {k: len(v) for k,v in identities.items()}, "unique_candidate_molecules": len(smiles),
              "candidate_sets": len(query_smiles), "candidate_entries": len(flat),
              "candidate_count_min": int(lengths.min()), "candidate_count_max": int(lengths.max()),
              "positive_counts": dict(Counter(positive_counts)), "fingerprint_bits": 4096, "fingerprint_radius": 2,
              "rdkit": rdBase.rdkitVersion, "elapsed_seconds": round(time.monotonic()-started),
              "test_used_for_training": False, "split_identity_overlap": 0,
              "metadata_identity_mismatch_rows": dict(identity_mismatches),
              "identity_matching": "RDKit InChIKey first 14 characters from SMILES, as official loader"}
    marker.write_text(json.dumps(report, indent=2))
    (ROOT / "results" / "data_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
