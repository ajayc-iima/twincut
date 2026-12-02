"""Stage-1 shortlist (top 32 per list) for a split -> data/scores/<split>_shortlist.npy.

Validation: also save each outer fold's stage-1 scores on both its training and held-out rows.
Any other split: the frozen stage 1 of models/fusion.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, paths  # noqa: E402
from twoexpert.validation import stage1_plan  # noqa: E402

if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("--released-controls", action="store_true",
                        help="keep the fixed control shortlist from a released validation score bundle")
    args = parser.parse_args()
    name = args.split
    if args.released_controls and name != "val":
        parser.error("--released-controls requires the validation split")
    d = np.load(paths.data() / f"scores/{name}.npz")
    valid = np.isfinite(d["mist_balanced"])
    if name == "val":
        fold_ids, fold_scores = stage1_plan(dict(d))
        np.savez_compressed(paths.data() / "scores/val_fold_plan.npz", fold_ids=fold_ids, scores=fold_scores)
        if args.released_controls:
            np.save(paths.data() / "scores/val_shortlist.npy", np.isfinite(d["forward2"]))
            sys.exit()
        # Keep the released shortlist convention for frozen-model controls and refits.
        X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid)
        s = fusion.out_of_fold(X.astype(np.float32), valid, d["labels"], d["sodium"], d["keys"]).astype(np.float32)
    else:
        st = json.loads((paths.MODELS / "fusion.json").read_text())["stage1"]
        X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid, st["floors"])
        s = fusion.score(X.astype(np.float64), valid, d["sodium"], st["weights"])
    np.save(paths.data() / f"scores/{name}_shortlist.npy", fusion.shortlist(s.astype(np.float64)))
