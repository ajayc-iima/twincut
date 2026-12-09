"""GLACIER in TwinCut's stage-2 slot on MassBank and fresh GNPS (plan: results/glacier_external_plan.json).

  python scripts/glacier_external.py massbank=<npy> gnps_fresh=<npy>
  python scripts/glacier_external.py gnps_fresh:gnps_fresh_subset500=<npy>   (seeded subset; plan fallback)

Each npy holds GLACIER similarities for data/glacier/<name>_top32.jsonl ([rows, 16, 4]: CE 20, 40, 60, recorded).
Stage-2 weights of every fused system are fitted once on all MassSpecGym validation spectra whose stored
out-of-fold stage-1 shortlist retains the target, from the stored validation GLACIER scores; nothing is fitted on
an external cohort. Writes results/glacier_external.json. Exploratory and descriptive: no test, no margin.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoexpert import fusion, metrics, paths  # noqa: E402
import revision_checks as rc  # noqa: E402
from validation_extensions import glacier_scores  # noqa: E402


def external_glacier(stem, npy, shape):
    out, recorded = np.full(shape, -np.inf, np.float32), np.zeros(shape[0], bool)
    s = np.load(npy)
    lines = (paths.data() / "glacier" / f"{stem}_top32.jsonl").open(encoding="utf8")
    for line, v in zip(lines, s, strict=True):
        r = json.loads(line)
        i, c = r["query"], r["cols"]
        recorded[i] = r["collision_energy"] is not None
        out[i, c] = v[:len(c), 3] if recorded[i] else v[:len(c), :3].mean(1)
    assert not np.isnan(out).any()
    return out, recorded


def design(d, top, g, recorded, forward=None, floors=None):
    """Standardised MIST balanced and whitened, standardised GLACIER split by recorded energy, optional raw forward."""
    fl = [None] * 3 if floors is None else floors
    b, fl[0] = fusion.standardise(d["mist_balanced"], top, fl[0])
    w, fl[1] = fusion.standardise(d["mist_whiten"], top, fl[1])
    ch = [b, w]
    if g is not None:
        x, fl[2] = fusion.standardise(g, top, fl[2])
        ch += [x * recorded[:, None], x * ~recorded[:, None]]
    if forward is not None:
        ch.append(np.where(top, forward, 0.))
    X = np.stack(ch, -1).astype(np.float32)
    assert np.isfinite(X).all()
    return X, fl


def main():
    import torch
    torch.set_num_threads(4)
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    val = rc.load("val")
    y, keys, na = val["labels"], val["keys"], val["sodium"]
    top = np.isfinite(val["forward2"])
    inside = (top & y).any(1)
    g, rec = glacier_scores(y.shape)
    # The stored validation shortlist (finite two-cut cells, on which the frozen stage 2 was fitted) differs from the
    # out-of-fold lists GLACIER was run on in a few tie-broken boundary cells. Those cells are dropped from the fitting
    # lists of every system here; the count is reported.
    missing = top & ~np.isfinite(g)
    top = top & np.isfinite(g)
    inside = (top & y).any(1)
    fit_note = dict(validation_cells_dropped=int(missing.sum()), spectra_affected=int(missing.any(1).sum()),
                    targets_dropped=int((missing & y).any(1).sum()))
    print("validation fitting lists:", fit_note)
    systems = {"MIST + GLACIER": dict(glacier=True, forward=None),
               "MIST + two-cut + GLACIER": dict(glacier=True, forward="forward2"),
               "MIST + single-cut": dict(glacier=False, forward="forward1")}
    fitted = {}
    for k, spec in systems.items():
        X, fl = design(val, top, g if spec["glacier"] else None, rec, val[spec["forward"]] if spec["forward"] else None)
        W = fusion.fit(X[inside], top[inside], y[inside], na[inside], keys[inside])
        fitted[k] = dict(weights=W.tolist(), floors=fl)
    out = dict(plan="results/glacier_external_plan.json", validation_fit=fit_note, weights=fitted, cohorts={})
    pc = lambda v: round(100 * v, 2)
    for label, spec in args.items():
        # label is the cohort name, or <cohort>:<list file stem> for a subset (e.g. gnps_fresh:gnps_fresh_subset500)
        name, stem = label.split(":", 1) if ":" in label else (label, label)
        npy = spec
        d = rc.load(name)
        s1, top_e, _, final = rc.run_cascade(d)
        ge, rec_e = external_glacier(stem, npy, d["labels"].shape)
        covered = np.isfinite(ge).any(1)
        assert np.isfinite(ge[top_e & covered[:, None]]).all(), f"{name}: GLACIER missing on shortlisted cells"
        p = d["primary"] & covered
        ge = np.where(top_e & ~covered[:, None], 0., ge)  # queries outside a subset: placeholder, never evaluated
        lab = d["labels"]
        h = {"TwinCut": metrics.hit1(final, lab)}
        for k, spec in systems.items():
            X, _ = design(d, top_e, ge if spec["glacier"] else None, rec_e,
                          d[spec["forward"]] if spec["forward"] else None, list(fitted[k]["floors"]))
            h[k] = metrics.hit1(fusion.score(X, top_e, d["sodium"], fitted[k]["weights"]), lab)
        h["GLACIER alone"] = metrics.hit1(np.where(top_e, ge, -np.inf), lab)
        kept = (top_e & lab).any(1)
        h = {k: np.where(kept, v, 0.)[p] for k, v in h.items()}
        kk, nn = d["keys"][p], d["sodium"][p]
        pairs = [("TwinCut", "MIST + GLACIER"), ("MIST + two-cut + GLACIER", "TwinCut"), ("MIST + GLACIER", "MIST + single-cut"),
                 ("TwinCut", "GLACIER alone")]
        rec_p = rec_e[p]
        out["cohorts"][stem] = dict(
            spectra=int(p.sum()), molecules=int(len(np.unique(kk))), subset_of_primary=bool(p.sum() < d["primary"].sum()), recorded_energy_share=float(rec_p.mean()), shortlist_recall=float(kept[p].mean()),
            top1={k: metrics.summary(v, kk, nn) for k, v in h.items()},
            contrasts={f"{a} - {b}": metrics.contrast(h[a], h[b], kk) for a, b in pairs})
        print("==", stem, int(p.sum()), "spectra; recall", pc(kept[p].mean()), "recorded energy", pc(rec_p.mean()))
        for k, v in h.items():
            print(f"  {k}: {pc(v.mean())} (per molecule {pc(metrics.macro(v, kk))})")
        for k, c in out["cohorts"][stem]["contrasts"].items():
            print(f"  {k}: {pc(c['diff'])} {[pc(x) for x in c['ci']]}, per molecule {pc(c['diff_macro'])} {[pc(x) for x in c['ci_macro']]}")
    (paths.RESULTS / "glacier_external.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
