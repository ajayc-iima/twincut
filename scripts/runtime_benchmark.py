"""Per-query cost of the released pipeline -> results/runtime.json.

Times, on a sample of validation spectra: fragmentation-hypothesis enumeration
(single-bond per candidate, two-bond tokens per shortlisted candidate), the
three-seed stage-1 forward score, the two-bond stage-2 score, listwise fusion,
and MIST inference. Each `total_s` covers all timed spectra (100 validation spectra; three seeds for
stage 1), so divide by 100 for a per-query time. Listwise fusion is timed over the stored test-list scores
(labels are not used). Setup costs (library load, basis export, checkpoint load)
are reported separately. Absolute times are CPU-specific; the pair counts and
the split between enumeration and scoring are hardware independent.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import fusion, mist, model as M, paths  # noqa: E402
from twoexpert.data import split_by_name  # noqa: E402
from twoexpert.library import BondLibrary, PairLibrary, single_bond_hypotheses, two_bond_tokens  # noqa: E402
from twoexpert.matching import pair_bundle  # noqa: E402

N = 100       # spectra for the forward stages
N_MIST = 10   # spectra for MIST inference


def summary(times, count=None):
    a = np.asarray(times, float)
    rec = dict(n=len(a), mean_ms=float(1000 * a.mean()), median_ms=float(1000 * np.median(a)),
               total_s=float(a.sum()))
    if count is not None:
        rec["items"] = int(count)
        rec["us_per_item"] = float(1e6 * a.sum() / max(count, 1))
    return rec


def main():
    import torch
    torch.set_num_threads(4)
    rec = {"note": "CPU timings on Windows ARM64 with four torch threads; absolute values are not "
                   "representative of the authors' cluster. Pair counts are hardware independent.",
           "spectra_timed": N}
    t0 = time.perf_counter()
    split = split_by_name("val")
    obs = split.observations()
    lib = BondLibrary(paths.data() / "libraries" / "val" / "bonds")
    rec["setup_library_s"] = time.perf_counter() - t0
    rt = np.load(paths.MODELS / "rate_table.npz")

    spec, col = np.nonzero(split.valid)
    keep = spec < N
    spec, col = spec[keep], col[keep]
    mol = lib.index(split.pool[spec, col])
    rec["candidates_per_query"] = float(len(spec) / N)

    models = [M.load(paths.MODELS / f"forward_single_bond_seed{s}.pt", rt, s, False) for s in (1051, 1052, 1053)]
    t0 = time.perf_counter()
    exported = [M.export_basis(m, lib) for m in models]
    rec["setup_basis_export_s"] = time.perf_counter() - t0
    times = []
    for basis, terms in exported:
        t0 = time.perf_counter()
        M.score_single_bond(spec, mol, split.conditions, obs, lib, basis, terms)
        times.append(time.perf_counter() - t0)
    rec["stage1_forward"] = summary(times, count=len(spec))
    rec["stage1_forward"]["pairs_per_query"] = float(len(spec) / N)

    pairs = PairLibrary(paths.data() / "libraries" / "val" / "pairs")
    top = np.load(paths.data() / "scores/val_shortlist.npy")
    spec2, col2 = np.nonzero(top[:N])
    mol2 = lib.index(split.pool[spec2, col2])
    m2 = M.load(paths.MODELS / "forward_two_bond_seed1051.pt", rt, 1051, True)
    bundle = pair_bundle(spec2, mol2, split.conditions, obs, lib, pairs)
    t0 = time.perf_counter()
    M.score_bundle([m2], bundle, lib, pairs)
    rec["stage2_forward"] = summary([time.perf_counter() - t0], count=len(spec2))
    rec["stage2_forward"]["pairs_per_query"] = float(len(spec2) / N)

    d = dict(np.load(paths.data() / "scores/test.npz"))
    model = json.loads((paths.MODELS / "fusion.json").read_text())
    valid = np.isfinite(d["mist_balanced"])
    t0 = time.perf_counter()
    fusion.apply_frozen(model, d["mist_balanced"], d["mist_whiten"], d["forward1"], d["sodium"], valid,
                        lambda t: d["forward2"])
    rec["fusion"] = summary([time.perf_counter() - t0], count=len(d["labels"]))
    rec["fusion"]["pairs_per_query"] = float(valid.sum() / len(d["labels"]))

    smiles = [split.metadata[int(i)]["smiles"] for i in np.linspace(0, len(split.metadata) - 1, 100).astype(int)]
    t0 = time.perf_counter()
    counts = [len(single_bond_hypotheses(s)[0]) for s in smiles]
    rec["single_bond_enumeration"] = summary([time.perf_counter() - t0], count=len(smiles))
    rec["single_bond_enumeration"]["hypotheses_per_candidate"] = float(np.mean(counts))

    ids = np.linspace(0, len(lib.ids) - 1, 20).astype(int)
    t0 = time.perf_counter()
    tokens = [len(two_bond_tokens(lib, int(i))[0]) for i in ids]
    rec["two_bond_enumeration"] = summary([time.perf_counter() - t0], count=len(ids))
    rec["two_bond_enumeration"]["tokens_per_candidate"] = float(np.mean(tokens))

    try:
        checkpoint = paths.data() / "raw/mist_msg_aug.ckpt"
        mist_src = paths.data() / "raw/MIST/src"
        loaded = mist.load_model(str(checkpoint), mist_src)
        queries = []
        for i in range(N_MIST):
            meta, peaks = split.metadata[i], split.peaks[i]
            queries.append(dict(precursor_mz=float(peaks[0, 0]), adduct=meta["adduct"], formula=meta["formula"],
                                instrument=meta["instrument_type"] or None,
                                mzs=peaks[1:, 0][peaks[1:, 0] > 0].tolist(),
                                intensities=peaks[1:, 1][peaks[1:, 0] > 0].tolist()))
        arrays = mist.compact_features(queries, mist_src)
        t0 = time.perf_counter()
        mist.predict(loaded, arrays)
        rec["mist_inference"] = summary([time.perf_counter() - t0], count=N_MIST)
        rec["mist_inference"]["queries"] = N_MIST
    except Exception as exc:  # keep the rest of the benchmark usable
        rec["mist_inference"] = {"error": f"{type(exc).__name__}: {exc}"}
    (paths.RESULTS / "runtime.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
