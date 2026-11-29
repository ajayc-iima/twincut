"""Convert an external query file (JSON lines, format in twoexpert/spectra.py) into data/<name>/.

Writes queries.npz (identifiers, peaks, conditions, pool, labels, keys, formulas), molecules.jsonl (unique candidate
SMILES in order of first appearance) and fingerprints_packed.npy. Needs RDKit.

  python scripts/ingest_queries.py path/to/massbank_queries.jsonl massbank
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402
from twoexpert.data import condition_codes  # noqa: E402
from twoexpert.spectra import peak_array, read_queries  # noqa: E402


def main(src, name):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    qs = read_queries(src)
    out = paths.data() / name
    out.mkdir(parents=True, exist_ok=True)
    lookup, fps = {}, []
    pool = np.full((len(qs), 256), -1, np.int32)
    for i, q in enumerate(qs):
        for j, s in enumerate(q["smiles"]):
            if s not in lookup:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    raise SystemExit(f"invalid candidate SMILES in {q['identifier']}: {s}")
                lookup[s] = len(lookup)
                fps.append(np.packbits(gen.GetFingerprintAsNumPy(mol)))
            pool[i, j] = lookup[s]
    labels = np.zeros(pool.shape, bool)
    for i, q in enumerate(qs):
        if q.get("target_index") is not None:
            labels[i, int(q["target_index"])] = True
    np.savez(out / "queries.npz", identifiers=np.array([str(q["identifier"]) for q in qs]),
             peaks=np.stack([peak_array(q) for q in qs]),
             conditions=condition_codes([q["adduct"] for q in qs], [q.get("instrument") for q in qs],
                                        [q.get("collision_energy") for q in qs]),
             pool=pool, labels=labels, keys=np.array([q.get("inchikey14", "") for q in qs]),
             formulas=np.array([q["formula"] for q in qs]))
    np.save(out / "fingerprints_packed.npy", np.asarray(fps, np.uint8).reshape(-1, 512))
    with (out / "molecules.jsonl").open("w", encoding="utf8") as f:
        for s in lookup:
            f.write(json.dumps(s) + "\n")
    print(name, len(qs), "queries,", len(lookup), "candidate molecules")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
