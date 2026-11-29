"""Accuracy by molecule size and candidate-list length, and validation reweighted to each external set's composition.

The data sets differ in precursor mass and list length, both of which change how hard retrieval is. Here every set is
split into the same bands, and validation spectra are reweighted so that the joint (mass band x length band)
distribution matches an external set. Uses data/scores/*.npz, data/scores/val_oof.npz and
reference/comparison_outcomes.npz. Writes results/strata.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402
from evaluate import bundle  # noqa: E402

MASS = [0, 200, 300, 400, 500, 1e9]
LENGTH = [0, 32, 128, 255, 256]  # 1-32, 33-128, 129-255, 256 candidates
MODEL = json.loads((paths.MODELS / "fusion.json").read_text())


def bands(d):
    m = np.digitize(d["precursor"], MASS[1:-1])
    n = np.isfinite(d["mist_balanced"]).sum(1)
    l = np.digitize(n, np.array(LENGTH[1:-1]) + .5)
    return m, l


def cascade_hits(name, d):
    if name == "val":
        oof = np.load(paths.data() / "scores/val_oof.npz")["final"].astype(np.float64)
        return np.where((np.isfinite(d["forward2"]) & d["labels"]).any(1), metrics.hit1(oof, d["labels"]), 0.)
    valid = np.isfinite(d["mist_balanced"])
    _, _, _, final = fusion.apply_frozen(MODEL, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"], valid,
                                         lambda top: d["forward2"])
    return metrics.hit1(final, d["labels"])


def main():
    ref = dict(np.load(paths.REFERENCE / "comparison_outcomes.npz"))
    out, cache = {}, {}
    for name in ("val", "massbank", "gnps", "gnps_fresh"):
        d = bundle(name)
        p = d.get("primary", np.ones(len(d["labels"]), bool))
        h = {"cascade": cascade_hits(name, d),
             "stack40": ref[f"{name}_stack40"].astype(np.float64),
             "mist_cosine": metrics.hit1(np.where(np.isfinite(d["mist_cosine"]), d["mist_cosine"], -np.inf), d["labels"])}
        m, l = bands(d)
        h = {k: v[p] for k, v in h.items()}
        m, l, keys = m[p], l[p], d["keys"][p]
        cache[name] = (h, m, l, keys)
        rec = dict(median_precursor=float(np.median(d["precursor"][p])),
                   median_list_length=float(np.median(np.isfinite(d["mist_balanced"]).sum(1)[p])), by_mass={}, by_length={})
        for label, b, edges in (("by_mass", m, MASS), ("by_length", l, LENGTH)):
            for i in range(len(edges) - 1):
                s = b == i
                if s.sum() >= 30:
                    rec[label][f"{edges[i]:g}-{edges[i + 1]:g}"] = dict(
                        spectra=int(s.sum()), molecules=int(len(np.unique(keys[s]))),
                        **{k: float(v[s].mean()) for k, v in h.items()},
                        cascade_minus_stack=metrics.contrast(h["cascade"][s], h["stack40"][s], keys[s])["diff"])
        out[name] = rec
    # validation reweighted to each external set's joint (mass band x length band) composition
    hv, mv, lv, kv = cache["val"]
    cell_v = mv * 10 + lv
    for name in ("massbank", "gnps", "gnps_fresh"):
        _, me, le, _ = cache[name]
        cell_e = me * 10 + le
        w = np.zeros(len(cell_v))
        covered = 0
        for c in np.unique(cell_e):
            target = (cell_e == c).mean()
            src = cell_v == c
            if src.any():
                w[src] = target / src.sum()
                covered += target
        out[f"val_reweighted_to_{name}"] = dict(
            external_share_covered=float(covered),
            **{k: float((w * v).sum() / w.sum()) for k, v in hv.items()})
    (paths.RESULTS / "strata.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
