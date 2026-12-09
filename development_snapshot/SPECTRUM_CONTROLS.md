# Controls for candidate-list shortcuts and training similarity

Audits of MassSpecGym v1.5 report that formula-known candidate lists can be ranked well without any spectrum: PubChem's default order alone reportedly scores 49.98% Hit@1. Gains on this benchmark therefore need controls showing they depend on the measurement and are not driven by near-duplicates of training molecules. Three controls were run on 2026-11-25. Every choice was made on validation. The one new Table 3 score is the single frozen run of the spectrum-free system. The similarity tables only re-slice frozen results.

## 1. Candidate position
- In every cached list, the correct molecule is column 0 (19,429 of 19,429 validation lists and 17,556 of 17,556 Table 3 lists). Any position-based rule would therefore be a leak.
- Evaluation is safe. `tied()` gives fractional credit to tied candidates, and the published `official()` sort breaks ties away from column 0. A tie occurs at the top of the incumbent for 1.26% of validation spectra and 1.07% of Table 3 spectra.
- The adopted components select shortlists in a tie-neutral way. finalist9, discord8 and ion8 keep or drop a whole tied group. The shortlist stores the target in slot 0 whenever it is present. The frozen finalist9 network is permutation-equivariant: shuffling the slots of 64 real validation lists changed its outputs by at most 7×10⁻⁷, against an output scale of 3.16. discord8's `Tournament` uses the same equivariant design. Library priors (chem_neighbors8, set9) sort by fingerprint and never see position.
- Rejected experiments that did break ties by position: the B1 gate (`top = argmax` of the incumbent) and the B2 stacker (`rank` from a stable sort). In tied lists both favour column 0, so neither may be reused unchanged. Neither was adopted.
- Not re-audited line by line: the older Round 4 base ensemble. An earlier project control that reassigned all channels except the structural prior among candidates reduced the Round 3 model to 3.26% (ROUND4_RESULT.md).

## 2. Spectrum-masked system
The masked system uses every cached spectrum-free channel: the Round 8 neighbourhood prior (weight 1), its set9 correction, and the structure-only decoy prior. Their weights were fitted on molecule-grouped validation folds, and all three folds chose set9 1.5 and structure 0.25.

| | Validation top-1 | Table 3 top-1 / 5 / 20 |
|---|---:|---:|
| Spectrum-free system | 37.97% (out-of-fold) | 6,592 (37.55%) / 53.90% / 68.12% |
| Spectral incumbent | 61.80% | 11,288 (64.30%) / 83.48% / 89.55% |
| Increment that needs the spectrum | +23.83 (95% CI +20.20 to +27.28) | **+26.75 (+22.94 to +30.69)** |

Without the spectrum, this project's priors reach 37.55%. That is below the published MIST reference (40.31%) and below the audit's supplied-order baseline, which these priors cannot use. The spectral channels add 26.75 points on top.

## 3. Similarity to training molecules
For each query molecule we took the maximum 4096-bit Morgan Tanimoto similarity to the 25,046 training-split query molecules. Median similarity is 0.46 on validation and 0.41 on Table 3. In the table, "+ graph" is the single-bond graph density at its validation weight (1.0), and "+ set9" is the library prior at weight 1.5.

**Table 3, top-1**

| Max Tanimoto | Spectra (molecules) | Incumbent | + graph | + set9 | Spectrum-free |
|---|---:|---:|---:|---:|---:|
| < 0.40 | 8,436 (1,877) | 57.25% | **60.12%** | 59.46% | 27.63% |
| 0.40–0.55 | 3,990 (696) | 65.34% | 66.84% | 69.52% | 35.14% |
| 0.55–0.70 | 2,884 (273) | 73.47% | 72.95% | 76.21% | 52.36% |
| ≥ 0.70 | 2,246 (149) | 77.11% | 77.34% | 80.10% | 60.06% |
| Excluding ≥ 0.70 | 15,310 | **62.42%** | 64.29% | 65.24% | 34.25% |
| All | 17,556 | 64.30% | 65.96% | 67.14% | 37.55% |

**Validation, top-1** (systems at their frozen weights. The + set9 column is in-sample here; its out-of-fold figure is 64.46%.)

| Max Tanimoto | Spectra (molecules) | Incumbent | + graph | + set9 | Spectrum-free |
|---|---:|---:|---:|---:|---:|
| < 0.40 | 7,455 (1,794) | 53.29% | **56.55%** | 55.31% | 20.81% |
| 0.40–0.55 | 4,797 (820) | 65.77% | 67.63% | 67.58% | 38.84% |
| 0.55–0.70 | 3,839 (386) | 71.61% | 73.34% | 77.29% | 52.71% |
| ≥ 0.70 | 3,338 (184) | 63.81% | 64.50% | 67.14% | 58.09% |
| Excluding ≥ 0.70 | 16,091 | 61.38% | 63.86% | 64.21% | 33.80% |

## Reading
- Most of the headline needs the spectrum. The spectrum-free floor is 37.55%, and the gap to the incumbent grows as molecules become less similar to training: 29.6 points below 0.40, against 17.1 points at ≥ 0.70 on Table 3.
- **Graph-cut evidence helps most on the least familiar molecules** (+2.87 points on Table 3 and +3.26 on validation below 0.40). It adds almost nothing at ≥ 0.70. This fits a mechanism that reads fragment masses instead of recalling training analogues.
- The set9 library prior shows the opposite pattern. Its largest gains are at 0.40–0.70 similarity (+4.2 and +2.7 points on Table 3), and it helps less than graph evidence on dissimilar molecules. This is why it is reported separately from the spectral headline.
- Excluding molecules with similarity ≥ 0.70, as the audit recommends, lowers the incumbent only from 64.30% to 62.42% on Table 3.

Reproduce: `python spectrum_free_control.py masked` then `python spectrum_free_control.py similarity`. Records: [masked](results/spectrum_free_control.json) · [similarity](results/similarity_strata.json).
