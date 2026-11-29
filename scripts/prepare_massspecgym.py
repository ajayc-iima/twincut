"""Download MassSpecGym v1.5 (pinned revision) and build data/massspecgym/.

Outputs: molecules.jsonl (SMILES; line = molecule id, in order of first appearance in the candidate file),
fingerprints_packed.npy (4,096-bit Morgan radius 2, no chirality), inchikeys.npy (first block), candidate_indices.npy /
candidate_offsets.npy / candidate_positive.npy (one candidate set per query structure), query_molecule_indices.npy,
peaks.npy [spectra, 61, 2], query_ids.npy, folds.npy (0 train, 1 val, 2 test), metadata.tsv.
Needs RDKit. Takes about an hour on 4 cores (the fingerprints of ~1M candidate molecules dominate).
"""
import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402
from twoexpert.spectra import peak_array  # noqa: E402

REPO = "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/018a9542378725cf5620423f930608730c36dd8c/data/"
FILES = {"MassSpecGym1.5.tsv": ("MassSpecGym1.5.tsv",
                                "50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a"),
         "MassSpecGym1.5_retrieval_candidates_formula.json": (
             "molecules/MassSpecGym1.5_retrieval_candidates_formula.json",
             "454636d2346aebb3cd87edc2efc3fa1bf91eb8e0219edff5880f02aa537ac954")}


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, (path, sha) in FILES.items():
        target = raw / name
        if not target.exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(REPO + path, target)
        with target.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha, f"checksum mismatch: {name}"


def fingerprint_batch(batch):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    out = []
    for s in batch:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"invalid SMILES {s}")
        out.append((np.packbits(gen.GetFingerprintAsNumPy(mol)), Chem.MolToInchiKey(mol)[:14]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raw, out = paths.data() / "raw", paths.data() / "massspecgym"
    download(raw)
    out.mkdir(parents=True, exist_ok=True)
    candidates = json.loads((raw / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())
    query_smiles = list(candidates)
    query_lookup = {s: i for i, s in enumerate(query_smiles)}
    lookup = {}
    for query, values in candidates.items():
        lookup.setdefault(query, len(lookup))
        for s in values:
            lookup.setdefault(s, len(lookup))
    smiles = list(lookup)
    lengths = np.asarray([len(candidates[s]) for s in query_smiles])
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    flat = np.empty(offsets[-1], np.int32)
    for i, s in enumerate(query_smiles):
        flat[offsets[i]:offsets[i + 1]] = [lookup[c] for c in candidates[s]]
    np.save(out / "candidate_indices.npy", flat)
    np.save(out / "candidate_offsets.npy", offsets)
    np.save(out / "query_molecule_indices.npy", np.asarray([lookup[s] for s in query_smiles], np.int32))
    with (out / "molecules.jsonl").open("w", encoding="utf8") as f:
        for s in smiles:
            f.write(json.dumps(s) + "\n")
    del candidates
    fps = np.zeros((len(smiles), 512), np.uint8)
    keys = np.zeros(len(smiles), "S14")
    batches = [smiles[i:i + 512] for i in range(0, len(smiles), 512)]
    with ProcessPoolExecutor(a.workers) as pool:
        k = 0
        for result in pool.map(fingerprint_batch, batches):
            fps[k:k + len(result)] = np.stack([x[0] for x in result])
            keys[k:k + len(result)] = [x[1] for x in result]
            k += len(result)
    np.save(out / "fingerprints_packed.npy", fps)
    np.save(out / "inchikeys.npy", keys)
    positive = np.zeros(len(flat), bool)
    for i, s in enumerate(query_smiles):
        lo, hi = offsets[i:i + 2]
        positive[lo:hi] = keys[flat[lo:hi]] == keys[lookup[s]]
    np.save(out / "candidate_positive.npy", positive)
    with (raw / "MassSpecGym1.5.tsv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    peaks = np.zeros((len(rows), 61, 2), np.float32)
    query_ids = np.empty(len(rows), np.int32)
    folds = np.empty(len(rows), np.uint8)
    fields = [k for k in rows[0] if k not in ("mzs", "intensities")]
    with (out / "metadata.tsv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for i, r in enumerate(rows):
            peaks[i] = peak_array(dict(mzs=np.fromstring(r["mzs"], sep=","), intensities=np.fromstring(r["intensities"], sep=","),
                                       precursor_mz=r["precursor_mz"]))
            query_ids[i] = query_lookup[r["smiles"]]
            folds[i] = {"train": 0, "val": 1, "test": 2}[r["fold"]]
            w.writerow({k: r[k] for k in fields})
    np.save(out / "peaks.npy", peaks)
    np.save(out / "query_ids.npy", query_ids)
    np.save(out / "folds.npy", folds)
    print(len(rows), "spectra,", len(smiles), "molecules,", len(query_smiles), "candidate sets", flush=True)


if __name__ == "__main__":
    main()
