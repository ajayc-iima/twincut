"""MIST posteriors and the cosine / balanced / whiten similarity arrays for a split.

  python scripts/score_mist.py val --compact data/raw/msg_compact/val/part_00000   # released MIST features
  python scripts/score_mist.py massbank --queries path/to/massbank_queries.jsonl   # featurised here

Needs the MIST package (github.com/coleygroup/MIST, commit 48e339b) and its MassSpecGym 4M-augmented checkpoint
mist_msg_aug.ckpt (Zenodo 10.5281/zenodo.23303289, sha256 9f251d77...b177) in data/raw/.
Writes data/mist/<split>_posterior.npy and the arrays mist_cosine, mist_balanced, mist_whiten of data/scores/<split>.npz.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import mist, paths  # noqa: E402
from twoexpert.data import split_by_name, update_scores  # noqa: E402
from twoexpert.spectra import read_queries  # noqa: E402

CKPT_SHA256 = "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--compact", type=Path, help="released compact feature folder (MassSpecGym folds)")
    inputs.add_argument("--queries", type=Path, help="query file (external sets)")
    ap.add_argument("--checkpoint", type=Path, default=paths.data() / "raw/mist_msg_aug.ckpt")
    ap.add_argument("--mist-src", type=Path, help="MIST source folder if the package is not installed")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    with a.checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == CKPT_SHA256, "unexpected MIST checkpoint"
    split = split_by_name(a.split)
    if a.compact:
        names = np.load(a.compact / "names.npy")
        lookup = {s.split("_collision")[0]: i for i, s in enumerate(names)}
        order = np.array([lookup[i] for i in split.identifiers])
        keys = ("form_vec", "ion_vec", "intens", "peak_type", "lengths", "instruments")
        arrays = {k: np.load(a.compact / f"{k}.npy", mmap_mode="r")[order] for k in keys}
    else:
        byid = {str(q["identifier"]): q for q in read_queries(a.queries)}
        arrays = mist.compact_features([byid[i] for i in split.identifiers], a.mist_src)
    prob = mist.predict(mist.load_model(a.checkpoint, a.mist_src), arrays)
    (paths.data() / "mist").mkdir(exist_ok=True)
    np.save(paths.data() / f"mist/{a.split}_posterior.npy", prob)
    update_scores(a.split, labels=split.labels, keys=split.keys, sodium=split.sodium, identifiers=split.identifiers,
                  precursor=np.asarray(split.peaks[:, 0, 0]),
                  **mist.score_split(split, prob))


if __name__ == "__main__":
    main()
