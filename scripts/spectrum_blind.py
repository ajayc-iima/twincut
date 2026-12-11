"""How much accuracy can the cascade reach without the spectrum? Validation only.

Both MIST similarities contain a term that depends only on the candidate list: -sum_b f_b logit q_b (balanced) and
-<f, f>_K (whitened). The control keeps only candidate-list information: the balanced channel is its list-only term
(logit p = 0), the whitened channel gets the clipped all-candidate bit mean as p (it centres on the distinct-fingerprint
mean, so a small residual can remain), and every forward score is 0. This script
runs that spectrum-blind cascade, and also the published leaderboard's spectrum-blind references are quoted in the
paper. Writes results/spectrum_blind.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, mist, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402


def main():
    split = Split("val")
    d = dict(np.load(paths.data() / "scores/val.npz"))
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    valid = split.valid
    bal = np.full(valid.shape, -np.inf, np.float32)
    whi = np.full(valid.shape, -np.inf, np.float32)
    for ix, mols in split.groups():
        packed = np.asarray(split.fingerprints[mols])
        bits = np.unpackbits(packed, axis=-1).astype(np.float32)
        q = (bits.sum(0) + .5) / (len(bits) + 1)
        p = np.repeat(np.clip(bits.mean(0), 1e-6, 1 - 1e-6)[None], len(ix), 0)  # posterior = list frequencies
        bal[ix, :len(mols)] = -(np.log(q / (1 - q)) @ bits.T)  # balanced with logit p = 0
        whi[ix, :len(mols)] = mist.whiten(packed, p)            # p - freq = 0, leaves -<f, f>_K
    forward = np.where(valid, 0., -np.inf)                      # no peaks: every candidate scores 0
    model = json.loads((paths.MODELS / "fusion.json").read_text())
    _, top, _, final = fusion.apply_frozen(model, bal, whi, forward, sodium, valid, lambda t: np.where(t, 0., -np.inf))
    h = metrics.hit1(final, y)
    matched_top = np.isfinite(d["forward2"])
    stage2 = model["stage2"]
    matched, _ = fusion.features(d["mist_balanced"], d["mist_whiten"], d["forward2"], matched_top, stage2["floors"])
    matched_scores = fusion.score(matched, matched_top, sodium, stage2["weights"])
    rec = dict(note="validation only; frozen weights; spectrum replaced by an uninformative one",
               spectrum_blind_top1=float(h.mean()), spectrum_blind_ci=metrics.bootstrap_ci(h, keys),
               random_top1=float((1 / valid.sum(1)).mean()), stage1_shortlist_recall=float((top & y).any(1).mean()),
               matched_frozen_top1=float(metrics.hit1(matched_scores, y).mean()))
    (paths.RESULTS / "spectrum_blind.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
