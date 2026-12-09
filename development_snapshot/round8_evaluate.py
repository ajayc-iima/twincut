"""Select the round-eight additions on validation, freeze them, then score Table 3."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from paper_quicksort import numpy124_argsort

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
CACHE = WORK / "massspecgym_data/cache"
RESULTS = ROOT / "results"
FREEZE = RESULTS / "round8_freeze.json"
DEFAULT_GRID = [0., .125, .25, .5, 1.]
GRID = {"tournament": [0., .25, .5, 1.], "response": DEFAULT_GRID, "adduct": DEFAULT_GRID,
        "topology": [0., .5, 1., 2., 4.], "second_view": DEFAULT_GRID, "fragment_contrast": DEFAULT_GRID,
        "neighborhood": [0., .25, .5, 1., 2.]}


def digest(path):
    if path.suffix in (".py", ".json"):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def artifact_id(path):
    if path.is_relative_to(WORK):
        return "work/" + path.relative_to(WORK).as_posix()
    return "project/" + path.relative_to(ROOT).as_posix()


def load(split):
    base = np.load(WORK / "round6" / split / "round4.npy")
    if split == "val":
        with np.load(RESULTS / "mist_v2_cosine_full_val.scores.npz") as f:
            labels, counts, q = f["labels"], f["counts"], f["query_ids"]
            rows = np.flatnonzero(np.load(CACHE / "folds.npy") == 1)
            assert np.array_equal(rows, f["rows"])
            assert np.array_equal(q, np.load(CACHE / "query_ids.npy")[rows])
        ids = np.load(CACHE / "query_molecule_indices.npy")[q]
        keys = np.load(CACHE / "inchikeys.npy", mmap_mode="r")[ids]
    else:
        path = WORK / "paper_table3"
        labels = np.load(path / "labels.npy")
        counts = np.load(path / "counts.npy")
        keys = np.load(path / "keys.npy")[np.load(path / "target.npy")]
    valid = np.arange(base.shape[1]) < counts[:,None]
    assert np.array_equal(valid, np.isfinite(base)) and np.all(labels.sum(1) == 1)
    assert not (labels & ~valid).any()
    return base, labels, valid, keys


def normalized(path, valid, floor):
    a = np.load(path)
    assert np.array_equal(np.isfinite(a), valid)
    a[~valid] = 0.
    count = valid.sum(1, keepdims=True)
    mean = a.sum(1, keepdims=True, dtype=np.float64) / count
    a -= mean.astype("f")
    a[~valid] = 0
    scale = np.sqrt(np.einsum("ij,ij->i", a, a)[:, None] / count)
    if floor is None:
        nonzero = scale[scale > 1e-6]
        floor = max(.0001, float(np.median(nonzero)) * .5) if len(nonzero) else .0001
    np.divide(a, scale.clip(floor).astype("f"), out=a)
    return a.clip(-6., 6.), floor


def channel(name, split, valid, floors):
    if name == "neighborhood":
        d = np.load(WORK / "density8/neighbors" / (split + ".npy"))
        assert np.array_equal(np.isfinite(d), valid)
        d[~valid] = 0
        return d
    if name in ("tournament", "topology"):
        if name == "tournament":
            filename = "val_oof_delta.npy" if split == "val" else "paper_delta.npy"
            path = WORK / "discord8" / filename
        else:
            path = WORK / "ion8" / (split + ".npy")
        d = np.load(path)
        assert d.shape == valid.shape and np.isfinite(d).all() and not np.any(d[~valid])
        return d
    if name in ("response", "adduct"):
        folder = WORK / "response8" / split
        components = ["ions", "losses", "spacing"] if name == "response" else ["adduct"]
    else:
        folder = WORK / "views8" / split
        components = [{"second_view": "view_delta", "fragment_contrast": "fragment_delta"}[name]]
    total = np.zeros(valid.shape, dtype=np.float32)
    for c in components:
        d, floor = normalized(folder / (c + ".npy"), valid, floors.get(c))
        floors[c] = floor
        total += d / len(components)
    return total


def tied(scores, labels):
    top = scores == scores.max(1, keepdims=True)
    return (top & labels).sum(1) / top.sum(1)


def freeze():
    base, labels, valid, keys = load("val")
    _, group = np.unique(keys, return_inverse=True)
    n = np.bincount(group)
    partitions = np.array_split(np.random.default_rng(337).permutation(len(n)), 3)
    fold = np.empty(len(n), dtype=int)
    for i, gids in enumerate(partitions):
        fold[gids] = i
    fold = fold[group]
    pool = base.copy()
    floors, choice, history = {}, {}, {}
    for name, grid in GRID.items():
        step = channel(name, "val", valid, floors)
        before = tied(pool, labels)
        candidates = []
        for w in grid:
            hit = tied(pool + w * step, labels)
            delta = hit - before
            macro = float((np.bincount(group, weights=delta) / n).mean())
            ds = [float(delta[fold == k].mean()) for k in range(3)]
            utility = .75 * delta.mean() + .25 * macro
            admitted = (utility >= .00075 and macro > 0 and sum(x > 0 for x in ds) >= 2)
            candidates.append(dict(weight=w, uniform=float(hit.mean()), macro_gain=macro,
                                   fold_gains=ds, utility=float(utility), admitted=bool(admitted)))
        eligible = [i for i, c in enumerate(candidates) if c["admitted"]]
        j = max(eligible, key=lambda i: candidates[i]["utility"]) if eligible else 0
        choice[name] = grid[j]
        history[name] = candidates
        pool += grid[j] * step
        print(name, choice[name], candidates[j]["uniform"], flush=True)
    checkpoints = [ROOT / "references/ion_response8.pt", WORK / "discord8/model.pt", WORK / "density8/neighbors/model.ubj",
                   WORK / "ion8/encoder.pt", WORK / "mist_msg_aug.ckpt"]
    sources = [Path(__file__), ROOT / "discord8.py", ROOT / "likelihood8.py", ROOT / "ion_response8.py",
               ROOT / "peak_views8.py", ROOT / "ion8.py", ROOT / "chem_neighbors8.py", ROOT / "chem_density8.py"]
    record = dict(selection="Forward addition in fixed order. Utility is 75% per-spectrum and 25% per-molecule uniform Hit@1. Each admitted change must gain at least 0.075 percentage points of utility, improve molecule macro and improve two of three molecule folds.",
                  choices=choice, floors=floors, history=history, spectra=len(keys), molecules=len(n),
                  validation_uniform=float(tied(pool, labels).mean()), baseline_uniform=float(tied(base,labels).mean()),
                  sha256={artifact_id(p):digest(p) for p in checkpoints+sources})
    FREEZE.write_text(json.dumps(record, indent=2))


def official(scores, labels, valid):
    hits = np.empty((len(labels), 3), np.int8)
    for i, n in enumerate(valid.sum(1)):
        order = numpy124_argsort(scores[i, :n].tolist())[::-1]
        for col, k in enumerate((1,5,20)):
            hits[i, col] = labels[i, order[:k]].any()
    return hits


def paper():
    r = json.loads(FREEZE.read_text())
    for relative, expected in r["sha256"].items():
        location, path = relative.split("/", 1)
        assert digest({"project": ROOT, "work": WORK}[location] / path) == expected, relative
    base, labels, valid, keys = load("paper")
    total = base.copy()
    for name, w in r["choices"].items():
        if name == "neighborhood":
            without_pool_head = official(total, labels, valid)
            neighborhood = channel(name, "paper", valid, r["floors"])
            pool_only = official(np.where(valid,neighborhood,-np.inf), labels,valid)
        if w:
            total += w * channel(name, "paper", valid, r["floors"])
    old = official(base, labels, valid)
    new = official(total, labels, valid)
    assert old.sum(0).tolist() == [9253, 12235, 14293]
    assert len(keys) == 17556 and len(np.unique(keys)) == 2995
    _, group = np.unique(keys, return_inverse=True)
    count = np.bincount(group)
    rng = np.random.default_rng(821)
    delta = new - old
    totals = np.stack([np.bincount(group, weights=d) for d in delta.T], axis=1)
    bootstrap = []
    for _ in range(5000):
        draw = rng.integers(len(count), size=len(count))
        bootstrap.append(totals[draw].sum(0) / count[draw].sum())
    record = dict(spectra=len(keys), molecules=len(count), k=[1,5,20], choices=r["choices"],
                  baseline_counts=old.sum(0).tolist(), new_counts=new.sum(0).tolist(),
                  without_new_pool_head_counts=without_pool_head.sum(0).tolist(), new_pool_head_alone_counts=pool_only.sum(0).tolist(),
                  baseline=old.mean(0).tolist(), new=new.mean(0).tolist(),
                  new_top1=int((delta[:,0] == 1).sum()), lost_top1=int((delta[:,0] == -1).sum()),
                  change=delta.sum(0).tolist(), paired_cluster_95=np.quantile(bootstrap,[.025,.975],axis=0).T.tolist(),
                  macro_delta=(totals / count[:,None]).mean(0).tolist(), uniform=float(tied(total,labels).mean()),
                  baseline_uniform=float(tied(base,labels).mean()), freeze_sha256=digest(FREEZE))
    stages = {}
    for desc, earlier, later in (("spectral_additions", old, without_pool_head),
                                  ("new_pool_head_increment", without_pool_head, new)):
        d = later - earlier
        by_mol = np.stack([np.bincount(group,weights=v) for v in d.T],axis=1)
        boot = []
        for _ in range(3000):
            z = rng.integers(len(count),size=len(count))
            boot.append(by_mol[z].sum(0)/count[z].sum())
        stages[desc] = dict(count=d.sum(0).tolist(), paired95=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    record["stages"] = stages
    (RESULTS / "round8_exact.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze","paper"])
    if p.parse_args().stage == "freeze":
        freeze()
    else:
        paper()
