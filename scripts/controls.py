"""Controls on the frozen two-expert cascade -> results/controls.json.

1. Candidate order: every list is shuffled (3 seeds); scores must permute with the candidates and Hit@1, Hit@5 and
   MRR must not change. The only order-dependent step is the 1e-6 tie-break noise at the shortlist boundary, whose
   exposure is counted.
2. Spectrum swap (validation): each list keeps its shortlist and target but both experts read the spectrum of the
   nearest-precursor spectrum of the same ion type from another molecule. Needs data/mist/val_posterior.npy and
   forward2_swap (scripts/score_forward.py val --two-bond --swap). Frozen weights, so validation is in sample here.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import controls, fusion, metrics, mist, paths  # noqa: E402
from twoexpert.data import Split  # noqa: E402

MODEL = json.loads((paths.MODELS / "fusion.json").read_text())


def bundle(name):
    d = np.load(paths.data() / f"scores/{name}.npz")
    return {k: d[k] for k in d.files}


def stage2(bal, whi, f2, top, sodium):
    X, _ = fusion.features(bal, whi, f2, top, MODEL["stage2"]["floors"])
    return fusion.score(X.astype(np.float64), top, sodium, MODEL["stage2"]["weights"])


def stage1(bal, whi, f1, valid, sodium):
    X, _ = fusion.features(bal, whi, f1, valid, MODEL["stage1"]["floors"])
    return fusion.score(X.astype(np.float64), valid, sodium, MODEL["stage1"]["weights"])


def mrr(s, y):
    truth = s[y][:, None]
    return 1 / ((s > truth).sum(1) + ((s == truth).sum(1) + 1) / 2)


def order_control(name):
    d = bundle(name)
    y, sodium = d["labels"], d["sodium"]
    valid = np.isfinite(d["mist_balanced"])
    top = np.isfinite(d["forward2"])
    s1 = stage1(d["mist_balanced"], d["mist_whiten"], d["forward1"], valid, sodium)
    final = stage2(d["mist_balanced"], d["mist_whiten"], d["forward2"], top, sodium)
    base = dict(hit1=metrics.hit1(final, y), hit5=metrics.hitk(np.where(top, final, -1e30), y, 5),
                mrr=np.where((top & y).any(1), mrr(np.where(top, final, -1e30), y), 0.))
    out = []
    for seed in (1, 2, 3):
        arrays = {k: d[k] for k in ("mist_balanced", "mist_whiten", "forward1", "forward2")}
        arrays.update(labels=y, top=top)
        p, perm = controls.permute_lists(arrays, valid, seed)
        inv = np.argsort(perm, 1)
        p1 = stage1(p["mist_balanced"], p["mist_whiten"], p["forward1"], valid, sodium)
        moved = np.take_along_axis(fusion.shortlist(p1), inv, 1) != fusion.shortlist(s1)
        pf = stage2(p["mist_balanced"], p["mist_whiten"], p["forward2"], p["top"], sodium)
        back = np.take_along_axis(pf, inv, 1)
        out.append(dict(seed=seed, stage1_max_abs_change=float(np.abs(np.where(valid, np.take_along_axis(p1, inv, 1) - s1, 0.)).max()),
                        final_max_abs_change=float(np.abs(np.where(top, back - final, 0.)).max()),
                        hit1_change=float((metrics.hit1(pf, p["labels"]) - base["hit1"]).mean()),
                        hit5_change=float((metrics.hitk(np.where(p["top"], pf, -1e30), p["labels"], 5) - base["hit5"]).mean()),
                        mrr_change=float((np.where((p["top"] & p["labels"]).any(1), mrr(np.where(p["top"], pf, -1e30), p["labels"]), 0.) - base["mrr"]).mean()),
                        shortlist_cells_changed_by_tie_noise=int(moved.sum()),
                        targets_exposed=int((moved & y).any(1).sum())))
    tied_top = (final == final.max(1, keepdims=True)).sum(1) > 1
    return dict(lists=int(len(y)), lists_with_tied_top=float(tied_top.mean()), permutations=out)


def swap_control():
    d = bundle("val")
    split = Split("val")
    y, sodium, keys = d["labels"], d["sodium"], d["keys"]
    top = np.isfinite(d["forward2"])
    inside = (top & y).any(1)
    donor = controls.swap_donors(keys, sodium, np.asarray(split.peaks[:, 0, 0]))
    prob = np.load(paths.data() / "mist/val_posterior.npy", mmap_mode="r")
    swapped = mist.score_split(split, np.asarray(prob[donor]))
    arms = {"matched": (d["mist_balanced"], d["mist_whiten"], d["forward2"]),
            "both experts read the donor spectrum": (swapped["mist_balanced"], swapped["mist_whiten"], d["forward2_swap"]),
            "forward expert only": (d["mist_balanced"], d["mist_whiten"], d["forward2_swap"]),
            "MIST only": (swapped["mist_balanced"], swapped["mist_whiten"], d["forward2"])}
    hits = {k: np.where(inside, metrics.hit1(stage2(*v, top, sodium), y), 0.) for k, v in arms.items()}
    rec = dict(spectra=int(len(y)), donors_same_molecule=int((keys[donor] == keys).sum()),
               chance_within_shortlist=float(np.where(inside, controls.chance_hit1(top), 0.).mean()), arms={})
    for k, h in hits.items():
        rec["arms"][k] = dict(top1=float(h.mean()), minus_matched=metrics.contrast(h, hits["matched"], keys))
    return rec


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    rec = dict(order={n: order_control(n) for n in ("val", "massbank", "gnps")}, swap=swap_control())
    (paths.RESULTS / "controls.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
