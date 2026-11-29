"""The inverse expert: the released MIST model (MassSpecGym + 4M augmentation, Zenodo 10.5281/zenodo.23303289).

MIST predicts a 4,096-bit Morgan fingerprint posterior p from the spectrum. Each candidate (binary fingerprint f) is
then scored two ways:

  balanced  sum_b f_b [logit p_b - logit q_b], with q_b the Jeffreys-smoothed frequency of bit b in the list
  whiten    a ridge-regularised Mahalanobis similarity in the space of the list's own fingerprints: bits are
            centred on the list frequency and scaled by (0.04 + q(1-q))^-1/4, and the score is 2 <p, f>_K - <f, f>_K
            with K the inverse of (Gram + ridge) over the list (the ridge is max(1, 0.65 x mean Gram diagonal))

Cosine similarity, the published scoring rule, is kept as a baseline. All three depend only on the spectrum's
posterior and the candidate list.
"""
import sys
import types

import numpy as np

COMPACT_PEAKS = 10
SUBFORMULA_PPM = 20.0


def compact_features(queries, mist_src=None):
    """MIST input arrays for query records (twoexpert.spectra), reproducing the released compact caches:
    peaks merged at four decimals, sqrt intensity, top 60, subformula assignment at 20 ppm, top 10 by intensity."""
    from .npsort import numpy124_argsort
    if mist_src is not None and str(mist_src) not in sys.path:
        sys.path.insert(1, str(mist_src))
    sys.modules.setdefault("h5py", types.ModuleType("h5py"))  # only needed by MIST's HDF5 stores
    from mist.utils import chem_utils
    from mist.data.featurizers import assign_subformulae
    n = len(queries)
    form_vec = np.zeros((n, COMPACT_PEAKS + 1, 18), np.int16)
    intens = np.zeros((n, COMPACT_PEAKS + 1), np.float16)
    ion_vec = np.zeros((n, COMPACT_PEAKS + 1), np.uint8)
    peak_type = np.zeros((n, COMPACT_PEAKS + 1), np.uint8)
    lengths = np.zeros(n, np.uint8)
    instruments = np.zeros(n, np.uint8)
    for i, q in enumerate(queries):
        precursor = float(q["precursor_mz"])
        pooled = {}
        for a, b in zip(np.asarray(q["mzs"], np.float64).tolist(), np.asarray(q["intensities"], np.float64).tolist()):
            key = float(np.round(a, 4))
            if key not in pooled:
                pooled[key] = [a, b]
            else:
                pooled[key][1] = max(pooled[key][1], b)
        merged = np.asarray(list(pooled.values()), np.float64).reshape(-1, 2)
        merged = merged[(merged[:, 0] <= precursor + 1) & (merged[:, 1] > 0)]
        formula = q["formula"].rstrip("+-")
        table = None
        if len(merged):
            merged[:, 1] = np.sqrt(merged[:, 1] / merged[:, 1].max())
            merged = merged[np.argsort(merged[:, 1])[::-1][:60]]
            merged = merged[merged[:, 1] > 0.001]
            table = dict(mz=merged[:, 0].tolist(), ms2_inten=merged[:, 1].tolist()) if len(merged) else None
        t = assign_subformulae(dict(cand_form=formula, cand_ion=q["adduct"], output_tbl=table), SUBFORMULA_PPM)["output_tbl"]
        frags, ints, ions = [], [], []
        if t is not None:
            order = numpy124_argsort([float(x) for x in t["ms2_inten"]])[::-1][:COMPACT_PEAKS]
            frags = [t["formula"][k] for k in order]
            ints = [t["ms2_inten"][k] for k in order]
            ions = [t["ions"][k] for k in order]
        forms = [chem_utils.formula_to_dense(v) for v in frags] + [chem_utils.formula_to_dense(formula)]
        L = len(forms)
        form_vec[i, :L] = np.asarray(forms, np.int16)
        intens[i, :L] = np.asarray(ints + [1.0], np.float64).astype(np.float16)
        ion_vec[i, :L] = [chem_utils.get_ion_idx(v) for v in ions] + [chem_utils.get_ion_idx(q["adduct"])]
        peak_type[i, L - 1] = 3  # the precursor formula token
        lengths[i] = L
        instrument = q.get("instrument")
        instruments[i] = 2 if instrument in (None, "") else chem_utils.get_instr_idx(instrument)
    return dict(form_vec=form_vec, intens=intens, ion_vec=ion_vec, peak_type=peak_type, lengths=lengths,
                instruments=instruments)


def load_model(checkpoint, mist_src=None):
    import torch
    if mist_src is not None and str(mist_src) not in sys.path:
        sys.path.insert(1, str(mist_src))
    from mist.models import ScaledMIST
    ckpt = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = ScaledMIST(**ckpt["config"]["model"])
    model.load_state_dict(ckpt["ema_model"], strict=True)
    return model.eval()


def predict(model, arrays, batch=48):
    """Fingerprint posterior [n, 4096] (float32) for compact feature arrays."""
    import torch
    names = dict(form_vec="form_vec", ion_vec="ion_vec", intens="intens", types="peak_type", num_peaks="lengths",
                 instruments="instruments")
    n = len(arrays["lengths"])
    out = np.zeros((n, 4096), np.float32)
    order = np.argsort(arrays["lengths"], kind="stable")
    with torch.inference_mode():
        for start in range(0, n, batch):
            ids = order[start:start + batch]
            length = int(arrays["lengths"][ids].max())
            b = {}
            for key, src in names.items():
                v = arrays[src][ids]
                if v.ndim >= 2:
                    v = v[:, :length]
                b[key] = torch.from_numpy(np.ascontiguousarray(v)).to(
                    torch.float32 if key in ("form_vec", "intens") else torch.long)
            out[ids] = model(b)[0].numpy()
    return out


def cosine_and_balanced(prob, fp_bits):
    """prob [s, 4096] posteriors of spectra sharing one list; fp_bits [k, 4096] float32 candidate bits."""
    size = fp_bits.sum(1).clip(1)
    p = np.asarray(prob).clip(1e-6, 1 - 1e-6)
    logodds = np.log(p) - np.log1p(-p)
    cosine = (p @ fp_bits.T) / (np.linalg.norm(p, axis=1)[:, None] * np.sqrt(size))
    bg = (fp_bits.sum(0) + 0.5) / (len(fp_bits) + 1)
    balanced = (logodds - np.log(bg / (1 - bg))) @ fp_bits.T
    return cosine, balanced


def whiten(fp_packed, prob):
    """fp_packed [k, 512] packed candidate fingerprints; identical fingerprints get identical scores."""
    from scipy.linalg import cho_factor, cho_solve
    unique, inverse = np.unique(fp_packed, axis=0, return_inverse=True)
    binary = np.unpackbits(unique, axis=1).astype("float32")
    prob = np.asarray(prob)
    freq = binary.mean(0)
    active = (freq > 0) & (freq < 1)
    if not active.any():
        return np.zeros((len(prob), len(fp_packed)), np.float32)
    freq = freq[active]
    scale = (.04 + freq * (1 - freq)) ** (-.25)
    x = (binary[:, active] - freq) * scale
    p = (prob[:, active] - freq) * scale
    gram = x @ x.T
    ridge = max(1., .65 * np.trace(gram) / len(gram))
    system = gram.copy()
    system.flat[::len(gram) + 1] += ridge
    cf = cho_factor(system, check_finite=False)
    proj = cho_solve(cf, (p @ x.T).T, check_finite=False).T
    norm = cho_solve(cf, gram, check_finite=False).diagonal().clip(0)
    return (2 * proj - norm)[:, inverse.ravel()]


def score_split(split, prob):
    """MIST cosine, balanced and whiten arrays [n, 256] for a Split and its posteriors (row-aligned)."""
    out = {k: np.full(split.pool.shape, -np.inf, np.float32) for k in ("mist_cosine", "mist_balanced", "mist_whiten")}
    for ix, mols in split.groups():
        packed = np.asarray(split.fingerprints[mols])
        bits = np.unpackbits(packed, axis=-1).astype(np.float32)
        cos, bal = cosine_and_balanced(prob[ix], bits)
        out["mist_cosine"][ix, :len(mols)] = cos
        out["mist_balanced"][ix, :len(mols)] = bal
        out["mist_whiten"][ix, :len(mols)] = whiten(packed, prob[ix])
    return out
