# Spectral evidence and fingerprint ambiguity

The model made 8,303 first-choice errors across 17,556 paper test spectra. For each spectrum, we counted positive-intensity peaks below the precursor by more than the larger of 0.020 Da and 20 ppm. This excludes the precursor and heavier peaks. A retained peak is spectral evidence, though multiple peaks need not represent independent fragments.

| Fragment-like peaks | Spectra | Observed error | Error with common list-size mix |
|---|---:|---:|---:|
| 0–2 | 1,725 | 60.93% | 64.59% |
| 3–5 | 2,396 | 55.47% | 57.03% |
| 6–10 | 3,010 | 51.96% | 51.60% |
| 11–20 | 3,412 | 41.82% | 41.59% |
| 21–49 | 5,223 | 40.63% | 40.09% |
| 50+ | 1,790 | 45.25% | 44.48% |

The 0–2 versus 50+ peak groups differed by **+20.11 percentage points** in adjusted error rate (95% molecule bootstrap +13.16 to +27.02). Adjustment applies the same proportions of 1–16, 17–64, 65–255 and 256 candidate lists to each peak group. The interval resamples molecules and keeps those standard weights fixed. This is an observed association. Molecular class, instrument and collision energy may also influence difficulty.

The queries in the reproduction package contained at most 50 qualifying peaks. Repeating the analysis with the original v1.5 peak lists matched by spectrum ID gave a maximum of 298 and an adjusted sparse-minus-rich difference of +19.84 points. The numerical file includes every peak-count × candidate-count cell for both representations.

## Ambiguity of the molecular fingerprint

For **310 spectra** (1.77%), at least one candidate with different 2D connectivity had exactly the same 4,096 Morgan fingerprint bits as the target. Giving an oracle the true fingerprint and choosing uniformly from the matches would place the target first **98.66%** of the time across the full pool. That corresponds to 235.7 expected errors from ties alone.

Among the model’s 8,303 actual mistakes, the winning incorrect candidate shared all target fingerprint bits in 40 cases (0.48%). The remaining mistakes involved structures the fingerprint distinguishes. A graph representation or fragment-specific evidence could distinguish some fingerprint collisions. Neither this measurement nor a small number of peaks establishes that two structures are physically indistinguishable by MS/MS.

[All strata and bootstrap intervals](results/round6_sparse_evidence.json) · [Shortlist and error analysis](ROUND4_SHORTLIST_AND_ERROR_AUDIT.md)
