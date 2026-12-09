"""Matched GLACIER fusion and the three-cut test on validation (plan: results/validation_extensions_plan.json).

Needs data/glacier/: val_top16*, val_extra.jsonl, val_extra_glacier.npy (GLACIER on the new cells), val_top32_cells.npz,
two_bond_listA.npz and three_bond_listB.npz (scripts/three_bond.py). Missing parts are skipped.
Writes results/validation_extensions.json.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, metrics, paths  # noqa: E402

D = paths.data() / "glacier"


def glacier_scores(shape):
    """GLACIER similarity per cell (mean of 20, 40 and 60 when the energy is missing) and the recorded-energy flag."""
    out, recorded = np.full(shape, -np.inf, np.float32), np.zeros(shape[0], bool)
    for lines, scores in (("val_top16.jsonl", "val_top16_glacier.npy"), ("val_extra.jsonl", "val_extra_glacier.npy")):
        s = np.load(D / scores)
        for line, v in zip((D / lines).open(encoding="utf8"), s, strict=True):
            r = json.loads(line)
            i, c = r.get("query", r["row"]), r["cols"]
            recorded[i] = r["collision_energy"] is not None
            out[i, c] = v[:len(c), 3] if recorded[i] else v[:len(c), :3].mean(1)
    assert not np.isnan(out).any()
    return out, recorded


def main():
    import torch
    torch.set_num_threads(4)
    with np.load(paths.data() / "scores/val.npz") as z:
        d = {k: z[k] for k in ("labels", "keys", "sodium", "mist_balanced", "mist_whiten", "forward1", "forward1_seed1051", "forward2_cv")}
    y, keys, sodium = d["labels"], d["keys"], d["sodium"]
    with np.load(paths.data() / "scores/val_fold_plan.npz") as p:
        fold_ids, B = p["fold_ids"], [fusion.shortlist(s.astype(np.float64)) for s in p["scores"]]
    rows = np.arange(len(y))

    def evaluate(lists, standard, raw=(), groups=None):
        """Outer-fold Hit@1. standard / raw: score arrays used standardised within the list / as they are.
        groups: a spectrum mask; the last standardised channel then gets one weight inside and one outside it."""
        final = np.full(y.shape, -np.inf)
        for i, top in enumerate(lists):
            held = fold_ids == i
            train = ~held & (top & y).any(1)
            floors = [None] * len(standard)
            for part in (train, held):
                ch = []
                for j, s in enumerate(standard):
                    x, floors[j] = fusion.standardise(s[part], top[part], floors[j])
                    ch.append(x)
                if groups is not None:
                    x = ch.pop()
                    ch += [x * groups[part][:, None], x * ~groups[part][:, None]]
                ch += [np.where(top[part], s[part], 0) for s in raw]
                X = np.stack(ch, -1).astype(np.float32)
                assert np.isfinite(X).all()
                if part is train:
                    W = fusion.fit(X, top[part], y[part], sodium[part], keys[part])
                else:
                    final[part] = fusion.score(X, top[part], sodium[part], W)
        inside = (np.array(lists)[fold_ids, rows] & y).any(1)
        return np.where(inside, metrics.hit1(final, y), 0.)

    mist = [d["mist_balanced"], d["mist_whiten"]]
    out = {}
    released = evaluate(B, mist, [d["forward2_cv"]])
    if (D / "val_extra_glacier.npy").exists():
        g, recorded = glacier_scores(y.shape)
        with np.load(D / "val_top32_cells.npz") as z:
            A = [z["A"]] * 3
        f2 = d["forward2_cv"]
        if (D / "two_bond_listA.npz").exists():
            f2 = np.where(np.isfinite(f2), f2, np.load(D / "two_bond_listA.npz")["scores"])
        groups = {"all": rows >= 0, "recorded energy": recorded, "no recorded energy": ~recorded, "protonated": ~sodium, "sodiated": sodium}
        for name, lists in (("A_MIST_top32", A), ("B_TwinCut_stage1_top32", B)):
            h = {"MIST": evaluate(lists, mist), "MIST + GLACIER": evaluate(lists, mist + [g], groups=recorded),
                 "MIST + single-cut": evaluate(lists, mist, [d["forward1"]])}
            if all(np.isfinite(f2[t]).all() for t in lists):
                h["MIST + two-cut"] = evaluate(lists, mist, [f2])
                h["MIST + two-cut + GLACIER"] = evaluate(lists, mist + [g], [f2], groups=recorded)
            top = np.array(lists)[fold_ids, rows]
            inside = (top & y).any(1)
            for label, s in (("GLACIER alone", g), ("single-cut alone", d["forward1"]), ("two-cut alone", f2)):
                if np.isfinite(s[top]).all():
                    h[label] = np.where(inside, metrics.hit1(np.where(top, s, -np.inf), y), 0.)
            pairs = [("MIST + two-cut", "MIST + GLACIER"), ("MIST + single-cut", "MIST + GLACIER"), ("MIST + GLACIER", "MIST"),
                     ("MIST + two-cut + GLACIER", "MIST + two-cut"), ("two-cut alone", "GLACIER alone")]
            out[name] = dict(target_in_list=float(inside.mean()),
                             top1={k: {q: float(v[m].mean()) for q, m in groups.items()} | {"per molecule": metrics.macro(v, keys)} for k, v in h.items()},
                             contrasts={f"{a} - {b}": {q: metrics.contrast(h[a][m], h[b][m], keys[m]) for q, m in groups.items()}
                                        for a, b in pairs if a in h and b in h})
    if (D / "three_bond_listB.npz").exists():
        f3 = np.load(D / "three_bond_listB.npz")["scores"]
        single = evaluate(B, mist, [d["forward1_seed1051"]])
        three = evaluate(B, mist, [f3])
        top = np.array(B)[fold_ids, rows]
        inside = (top & y).any(1)
        alone = lambda s: np.where(inside, metrics.hit1(np.where(top, s, -np.inf), y), 0.)
        out["three_bond"] = dict(
            cascade={"single-cut": float(single.mean()), "one + two cuts (released)": float(released.mean()), "one + two + three cuts": float(three.mean())},
            alone={"one + two cuts": float(alone(d["forward2_cv"]).mean()), "one + two + three cuts": float(alone(f3).mean())},
            contrasts={"three-cut cascade - released": metrics.contrast(three, released, keys),
                       "three-cut alone - two-cut alone": metrics.contrast(alone(f3), alone(d["forward2_cv"]), keys)})
    (paths.RESULTS / "validation_extensions.json").write_text(json.dumps(out, indent=1))
    pc = lambda v: round(100 * v, 2)
    print("released cascade", pc(released.mean()))
    for n, r in out.items():
        print("==", n, {k: pc(v) for k, v in r.items() if isinstance(v, float)})
        for k in ("top1", "cascade", "alone"):
            for s, v in r.get(k, {}).items():
                print(f"  {s}: ", pc(v) if isinstance(v, float) else {q: pc(x) for q, x in v.items()})
        for s, v in r["contrasts"].items():
            for q, c in (v.items() if "all" in v else [("all", v)]):
                print(f"  {s} [{q}]: {pc(c['diff'])} {[pc(x) for x in c['ci']]}, per molecule {pc(c['diff_macro'])} {[pc(x) for x in c['ci_macro']]}")


if __name__ == "__main__":
    main()
