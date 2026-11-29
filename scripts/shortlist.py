"""Stage-1 shortlist (top 32 per list) for a split -> data/scores/<split>_shortlist.npy.

Validation: out-of-fold stage 1 (each spectrum shortlisted by a head fitted without its molecule).
Any other split: the frozen stage 1 of models/fusion.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, paths  # noqa: E402

if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    name = sys.argv[1]
    d = np.load(paths.data() / f"scores/{name}.npz")
    valid = np.isfinite(d["mist_balanced"])
    if name == "val":
        X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid)
        s = fusion.out_of_fold(X.astype(np.float32), valid, d["labels"], d["sodium"], d["keys"]).astype(np.float32)
    else:
        st = json.loads((paths.MODELS / "fusion.json").read_text())["stage1"]
        X, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid, st["floors"])
        s = fusion.score(X.astype(np.float64), valid, d["sodium"], st["weights"])
    np.save(paths.data() / f"scores/{name}_shortlist.npy", fusion.shortlist(s.astype(np.float64)))
