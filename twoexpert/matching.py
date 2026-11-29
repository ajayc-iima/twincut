"""Mass-window matching between observed peaks and candidate fragment hypotheses (numba).

Each peak j of spectrum r is a Gaussian of width sigma_j around its neutral-fragment mass. A hypothesis a of
molecule m matches peak j if |mass_a - center_j| < 5 sigma_j. Only hypotheses lighter than precursor - 1.5 Da
minus the charge carrier are allowed. For [M+Na]+ spectra each (spectrum, molecule) pair has two branches:
branch 0 keeps Na+ on the fragment, branch 1 is a protonated fragment formed after loss of a sodium-containing
neutral (the peak is shifted by Na - H).
"""
import math
import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

from .spectra import ION

_cache = {}


def _kernels():
    if _cache:
        return _cache
    from numba import njit
    ion0, ion1 = ION

    @njit
    def lower(masses, a, b, x):
        while a < b:
            mid = (a + b) // 2
            if masses[mid] < x:
                a = mid + 1
            else:
                b = mid
        return a

    @njit
    def count(spec, mol, nbranch, off, mass, precursor, centers, shift, sigma, weight, lim, nmatch):
        for p in range(len(spec)):
            r, m = spec[p], mol[p]
            begin, end = off[m], off[m + 1]
            width = precursor[r] - 1.5
            for b in range(nbranch[p]):
                carrier = ion1 if (nbranch[p] == 2 and b == 0) else ion0
                limit = lower(mass, begin, end, width - carrier)
                lim[p, b] = limit - begin
                k = 0
                for j in range(centers.shape[1]):
                    if weight[r, j] == 0:
                        break
                    x, sd = centers[r, j] + shift[p, b], sigma[r, j]
                    a = lower(mass, begin, limit, x - 5 * sd)
                    while a < limit and mass[a] < x + 5 * sd:
                        k += 1
                        a += 1
                nmatch[p, b] = k

    @njit
    def fill(spec, mol, nbranch, off, mass, precursor, centers, shift, sigma, weight, lim, moff, mj, ma, mk):
        """mk = log Gaussian kernel relative to a uniform density over the mass window."""
        for p in range(len(spec)):
            r, m = spec[p], mol[p]
            begin = off[m]
            width = precursor[r] - 1.5
            for b in range(nbranch[p]):
                limit = begin + lim[p, b]
                k = moff[p, b]
                for j in range(centers.shape[1]):
                    if weight[r, j] == 0:
                        break
                    x, sd = centers[r, j] + shift[p, b], sigma[r, j]
                    a = lower(mass, begin, limit, x - 5 * sd)
                    while a < limit and mass[a] < x + 5 * sd:
                        d = (mass[a] - x) / sd
                        mj[k] = j
                        ma[k] = a - begin
                        mk[k] = math.log(width * .39894228 / sd) - .5 * d * d
                        k += 1
                        a += 1

    @njit
    def fill_dz(spec, mol, nbranch, off, mass, precursor, centers, shift, sigma, weight, lim, moff, mj, ma, mdz):
        """As fill, but stores the standardised mass error dz instead of the log kernel."""
        for p in range(len(spec)):
            r, m = spec[p], mol[p]
            begin = off[m]
            for b in range(nbranch[p]):
                limit = begin + lim[p, b]
                k = moff[p, b]
                for j in range(centers.shape[1]):
                    if weight[r, j] == 0:
                        break
                    x, sd = centers[r, j] + shift[p, b], sigma[r, j]
                    a = lower(mass, begin, limit, x - 5 * sd)
                    while a < limit and mass[a] < x + 5 * sd:
                        mj[k] = j
                        ma[k] = a - begin
                        mdz[k] = (mass[a] - x) / sd
                        k += 1
                        a += 1

    @njit
    def score_single(spec, mol, nbranch, hyp, mass, kind, basis, precursor, centers, shift, sigma, weight, c,
                     logbase, u, u2, logbg, pi, out):
        """Single-bond forward log-likelihood ratio for many pairs on CPU (same value as model.pair_scores)."""
        npk = centers.shape[1]
        dens = np.zeros((2, npk))
        for p in range(len(spec)):
            r, m = spec[p], mol[p]
            begin, end = hyp[m], hyp[m + 1]
            width = precursor[r] - 1.5
            cc = c[r]
            bg = 1. / (1. + math.exp(-logbg[cc]))
            nb = nbranch[p]
            norms = np.zeros(2)
            dens[:] = 0.
            for b in range(nb):
                carrier = ion1 if (nb == 2 and b == 0) else ion0
                limit = lower(mass, begin, end, width - carrier)
                uu = u[cc] if b == 0 else u2[cc]
                for a in range(begin, limit):
                    lr = logbase[cc, kind[a]]
                    for d in range(basis.shape[1]):
                        lr += uu[d] * basis[a, d]
                    norms[b] += math.exp(lr)
                if norms[b] == 0:
                    continue
                for j in range(npk):
                    if weight[r, j] == 0:
                        break
                    x, sd = centers[r, j] + shift[p, b], sigma[r, j]
                    a = lower(mass, begin, limit, x - 5 * sd)
                    while a < limit and mass[a] < x + 5 * sd:
                        dd = (mass[a] - x) / sd
                        lr = logbase[cc, kind[a]]
                        for d in range(basis.shape[1]):
                            lr += uu[d] * basis[a, d]
                        dens[b, j] += width * .39894228 / sd * math.exp(-.5 * dd * dd + lr)
                        a += 1
            w0 = (1. - pi[cc]) if nb == 2 else 1.
            w1 = pi[cc] if nb == 2 else 0.
            if norms[0] == 0:
                w0 = 0.
            if nb < 2 or norms[1] == 0:
                w1 = 0.
            tot = w0 + w1
            if tot == 0:
                continue
            s = 0.
            for j in range(npk):
                if weight[r, j] == 0:
                    break
                ratio = 0.
                if w0 > 0:
                    ratio += w0 / tot * dens[0, j] / norms[0]
                if w1 > 0:
                    ratio += w1 / tot * dens[1, j] / norms[1]
                s += weight[r, j] * math.log(bg + (1 - bg) * ratio)
            out[p] = s

    _cache.update(lower=lower, count=count, fill=fill, fill_dz=fill_dz, score_single=score_single)
    return _cache


def branches(conditions, spec):
    """Number of carrier branches (2 for [M+Na]+) and the peak shift of each branch."""
    sodium = (conditions[spec] // 10) == 1
    nbranch = np.where(sodium, 2, 1).astype(np.int64)
    shift = np.zeros((len(spec), 2))
    shift[sodium, 1] = ION[1] - ION[0]
    return nbranch, shift


def match_tables(spec, mol, conditions, obs, offsets, masses, store="kernel"):
    """Window limits and peak matches of each (spectrum, molecule) pair against a mass-sorted hypothesis list.

    obs = (precursor, centers, sigma, weight); offsets/masses: per-molecule hypothesis offsets and masses.
    Returns dict(nbranch, lim [pairs, 2], match_off, mj (peak), ma (hypothesis within molecule), mk), where mk is the
    log kernel (store="kernel") or the standardised mass error (store="dz")."""
    k = _kernels()
    precursor, centers, sigma, weight = obs
    nbranch, shift = branches(conditions, spec)
    offsets = np.asarray(offsets, np.int64)
    lim = np.zeros((len(spec), 2), np.int64)
    nm = np.zeros((len(spec), 2), np.int64)
    k["count"](spec, mol, nbranch, offsets, masses, precursor, centers, shift, sigma, weight, lim, nm)
    off = np.r_[0, np.cumsum(nm.ravel())]
    total = int(off[-1])
    mj, ma, mk = np.zeros(total, np.uint8), np.zeros(total, np.int32), np.zeros(total, np.float32)
    k["fill" if store == "kernel" else "fill_dz"](spec, mol, nbranch, offsets, masses, precursor, centers, shift,
                                                 sigma, weight, lim, off[:-1].reshape(-1, 2), mj, ma, mk)
    return dict(nbranch=nbranch, lim=lim, match_off=off, mj=mj, ma=ma, mk=mk)


def pair_bundle(spec, mol, conditions, obs, lib, pairs=None):
    """Everything the torch model needs for a set of (spectrum, molecule-index) pairs.

    lib: BondLibrary; pairs: optional PairLibrary (two-bond tokens). The two-bond tables are stored as
    plim, pmatch_off, pj, pa and pdz (standardised mass error)."""
    b = match_tables(spec, mol, conditions, obs, lib.hyp, lib.mass)
    if pairs is not None:
        t = match_tables(spec, mol, conditions, obs, pairs.off, np.asarray(pairs.mass, np.float64), store="dz")
        b.update(plim=t["lim"], pmatch_off=t["match_off"], pj=t["mj"], pa=t["ma"], pdz=t["mk"])
    precursor, centers, sigma, weight = obs
    b.update(precursor=precursor.astype("f4"), sigma=sigma.astype("f4"))
    b.update(spec=np.asarray(spec, np.int64), mol=np.asarray(mol, np.int64), c=np.asarray(conditions, np.int64),
             weight=weight.astype("f4"), n_mol=len(lib.ids))
    return b
