"""Query records, peak preprocessing and acquisition conditions.

A query is one JSON object per line:
  identifier, precursor_mz, adduct ("[M+H]+" or "[M+Na]+"), instrument ("Orbitrap", "QTOF", ...),
  collision_energy (number or null), formula, mzs, intensities, smiles (candidate list, at most 256),
  inchikey14 (first InChIKey block of the correct structure; used for grouping only),
  target_index (position of the correct candidate; omit for unlabelled queries).
"""
import json

import numpy as np

PROTON, SODIUM = 1.00727647, 22.98922070
ION = (PROTON, SODIUM)
MAX_PEAKS = 60


def read_queries(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def peak_array(q):
    """[61, 2] array: row 0 = (precursor m/z, 1.1); rows 1.. = the 60 most intense peaks in 10-1000 m/z, m/z order,
    intensities scaled to a maximum of 1."""
    mz = np.asarray(q["mzs"], np.float64)
    intensity = np.asarray(q["intensities"], np.float64)
    keep = (mz >= 10) & (mz <= 1000)
    mz, intensity = mz[keep], intensity[keep]
    intensity = intensity / intensity.max()
    if len(mz) > MAX_PEAKS:
        selected = np.sort(np.argsort(intensity)[-MAX_PEAKS:])
        mz, intensity = mz[selected], intensity[selected]
    peaks = np.zeros((MAX_PEAKS + 1, 2), np.float32)
    peaks[0] = (float(q["precursor_mz"]), 1.1)
    peaks[1:len(mz) + 1, 0] = mz
    peaks[1:len(mz) + 1, 1] = intensity
    return peaks


def measurements(peaks, conditions):
    """Observation tables for the forward model.

    Returns precursor [n], centers [n, 60] (fragment m/z minus the charge carrier, ascending, unused peaks last),
    sigma [n, 60] (max(2.5 mDa, 12 ppm)) and weight [n, 60] (sqrt intensity of peaks below precursor - 1.5,
    summing to 1; 0 marks unused slots)."""
    precursor = peaks[:, 0, 0].copy()
    mz, intensity = peaks[:, 1:, 0], peaks[:, 1:, 1]
    weight = np.sqrt(intensity) * ((mz > 0) & (mz < precursor[:, None] - 1.5))
    weight /= weight.sum(1, keepdims=True).clip(1e-8)
    centers = mz.astype(np.float64) - np.asarray(ION)[conditions // 10, None]
    sigma = np.maximum(.0025, mz * 12e-6)
    order = np.argsort(np.where(weight > 0, centers, np.inf), axis=1)
    return (precursor, np.take_along_axis(centers, order, 1), np.take_along_axis(sigma, order, 1),
            np.take_along_axis(weight, order, 1))
