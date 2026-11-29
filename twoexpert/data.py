"""Uniform access to a set of query spectra and their candidate lists.

Two on-disk sources give the same view:
  * MassSpecGym (scripts/prepare_massspecgym.py writes data/massspecgym/): one global molecule table and candidate
    sets shared by all folds; Split("train" | "val") selects a fold.
  * an external query file (scripts/ingest_queries.py writes data/<name>/): Split.external(<dir>).

Attributes of a Split: peaks [n, 61, 2], conditions [n], keys [n] (InChIKey first block of the correct structure),
sodium [n], pool [n, 256] (molecule ids, -1 = no candidate), valid, labels [n, 256], molecules (path of the
JSON-lines SMILES table), fingerprints (packed 4,096-bit Morgan fingerprints of the molecule table),
identifiers [n].
"""
import csv
from pathlib import Path

import numpy as np

from . import paths
from .spectra import measurements

FOLDS = {"train": 0, "val": 1, "test": 2}


def condition_codes(adduct, instrument, collision_energy):
    sodium = np.asarray(adduct) == "[M+Na]+"
    orbitrap = np.asarray(instrument) == "Orbitrap"
    ce = np.array([np.nan if x in (None, "") else float(x) for x in collision_energy])
    scaled = (np.minimum(np.nan_to_num(ce), 200) / 100).astype(np.float32)
    energy = np.where(np.isfinite(ce), 1 + np.digitize(scaled, [.16, .31, .51]), 0)
    return (sodium.astype(int) * 10 + orbitrap.astype(int) * 5 + energy).astype(np.int64)


class Split:
    def __init__(self, fold, root=None):
        root = Path(root or paths.data() / "massspecgym")
        self.name, self.root = fold, root
        folds = np.load(root / "folds.npy")
        self.rows = np.flatnonzero(folds == FOLDS[fold])
        with (root / "metadata.tsv").open(encoding="utf8") as f:
            meta = [r for r in csv.DictReader(f, delimiter="\t") if r["fold"] == fold]
        assert len(meta) == len(self.rows)
        self.metadata = meta
        self.identifiers = np.array([r["identifier"] for r in meta])
        self.peaks = np.load(root / "peaks.npy", mmap_mode="r")[self.rows]
        self.conditions = condition_codes([r["adduct"] for r in meta], [r["instrument_type"] for r in meta],
                                          [r["collision_energy"] for r in meta])
        self.sodium = (self.conditions // 10) == 1
        self.query_ids = np.load(root / "query_ids.npy")[self.rows]
        offsets = np.load(root / "candidate_offsets.npy")
        flat = np.load(root / "candidate_indices.npy", mmap_mode="r")
        positive = np.load(root / "candidate_positive.npy", mmap_mode="r")
        n = len(self.rows)
        self.pool = np.full((n, 256), -1, np.int32)
        self.labels = np.zeros((n, 256), bool)
        for i, q in enumerate(self.query_ids):
            lo, hi = offsets[q], offsets[q + 1]
            self.pool[i, :hi - lo] = flat[lo:hi]
            self.labels[i, :hi - lo] = positive[lo:hi]
        self.valid = self.pool >= 0
        target = np.load(root / "query_molecule_indices.npy")[self.query_ids]
        self.keys = np.load(root / "inchikeys.npy", mmap_mode="r")[target].astype(str)
        self.molecules = root / "molecules.jsonl"
        self.fingerprints = np.load(root / "fingerprints_packed.npy", mmap_mode="r")

    @classmethod
    def external(cls, root):
        self = cls.__new__(cls)
        root = Path(root)
        self.name, self.root = root.name, root
        with np.load(root / "queries.npz") as f:
            for k in ("identifiers", "peaks", "conditions", "pool", "labels", "keys", "formulas"):
                setattr(self, k, f[k])
        self.sodium = (self.conditions // 10) == 1
        self.valid = self.pool >= 0
        self.molecules = root / "molecules.jsonl"
        self.fingerprints = np.load(root / "fingerprints_packed.npy", mmap_mode="r")
        self.rows = np.arange(len(self.peaks))
        return self

    def observations(self):
        """(precursor, centers, sigma, weight) for the forward model."""
        return measurements(np.asarray(self.peaks), self.conditions)

    def list_molecules(self):
        """Sorted unique molecule ids over all candidate lists."""
        return np.unique(self.pool[self.valid])

    def groups(self):
        """Spectra that share one candidate list: list of (spectrum indices, molecule ids)."""
        out = {}
        for i, row in enumerate(self.pool):
            out.setdefault(row.tobytes(), []).append(i)
        return [(np.array(ix), self.pool[ix[0]][self.pool[ix[0]] >= 0]) for ix in out.values()]


def update_scores(name, **arrays):
    """Add or replace arrays in data/scores/<name>.npz (score arrays: [n, 256] float32, -inf outside the lists)."""
    path = paths.data() / "scores" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = dict(np.load(path)) if path.exists() else {}
    old.update(arrays)
    np.savez_compressed(path, **old)


def split_by_name(name):
    return Split(name) if name in FOLDS else Split.external(paths.data() / name)
