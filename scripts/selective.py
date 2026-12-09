"""Selective prediction: accuracy of the cascade's top answer as a function of its own confidence.

Confidence is the softmax probability of the top-ranked candidate under the final scores (the fusion is a listwise
softmax, so this is the model's own probability). For each set we report accuracy among the most confident q% of
spectra (risk-coverage), on the external sets with the frozen model. (Out-of-fold validation scores exist only for
spectra whose target reached the shortlist, so validation is not used here.) Writes
results/selective.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from evaluate import bundle  # noqa: E402

COVERAGE = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]
MODEL = json.loads((paths.MODELS / "fusion.json").read_text())


def final_scores(name, d):
    if name == "val":
        return np.load(paths.data() / "scores/val_oof.npz")["final"].astype(np.float64)
    valid = np.isfinite(d["mist_balanced"])
    return fusion.apply_frozen(MODEL, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"], valid,
                               lambda top: d["forward2"])[3]


def main():
    out = {}
    for name in ("massbank", "gnps", "gnps_fresh"):
        d = bundle(name)
        s = final_scores(name, d)
        p = d.get("primary", np.ones(len(s), bool))
        s, y = s[p], d["labels"][p]
        h = metrics.hit1(s, y)
        z = np.where(np.isfinite(s), s, -np.inf)
        z = np.exp(z - z.max(1, keepdims=True))
        conf = z.max(1) / z.sum(1)
        order = np.argsort(-conf, kind="stable")
        # Assign 1.0 to the last bin. Include retrieval misses in every denominator.
        bins = np.clip(np.searchsorted(np.linspace(0, 1, 6), conf, side="right") - 1, 0, 4)
        reliability = []
        for i in range(5):
            mask = bins == i
            if mask.any():
                reliability.append(dict(bin=i, spectra=int(mask.sum()), mean_confidence=float(conf[mask].mean()),
                                        hit1=float(h[mask].mean())))
        out[name] = dict(spectra=int(len(h)), reliability=reliability, accuracy_at_coverage={f"{c:.2f}": float(h[order[:max(1, int(round(c * len(h))))]].mean())
                                                                   for c in COVERAGE},
                         mean_confidence=float(conf.mean()), mean_accuracy=float(h.mean()))
    (paths.RESULTS / "selective.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
