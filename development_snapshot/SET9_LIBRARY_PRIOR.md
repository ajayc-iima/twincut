# Candidate-library graph prior (set9), rebased on the incumbent

**This is a spectrum-free component.** set9 never reads the spectrum. It scores how closely each candidate resembles the real query molecules of the training split, compared with the decoys in the same candidate list. It works from fingerprint neighbourhoods within the list and corrects the Round 8 neighbourhood prior. Audits of MassSpecGym v1.5 report that ranking the candidate lists without any spectrum (for example in PubChem's default order) can reach about 50% Hit@1. Gains from this component therefore say nothing about spectral interpretation, and they are reported separately from the spectral headline.

## Training and selection
- The model `references/set9.ubj` was trained on training-split query molecules only. It excludes the 4,000 molecules that trained the earlier prior. A listwise objective compared each true molecule with its 12 hardest decoys and 12 random decoys. No validation or test molecule was used.
- The original `select()` measured set9 against the Round 8 freeze. The rebased stage (`python set9.py select-incumbent`) adds `w × set9` to the current incumbent: finalist9 + delta + fragment likelihood + fragment intensity, which scores 64.30% on Table 3. The weight was chosen on the project-standard molecule folds. The gate was registered before scoring: a gain of at least 0.3 points, a paired lower endpoint above zero, and a molecule-macro gain above zero.
- Robustness fix: duplicate fingerprints within a candidate list could receive scores up to 0.0058 apart, depending only on their order in the list (float32 sums moved tree splits). set9 sees only fingerprints, so its output is now averaged over identical fingerprints within each list. A permutation self-check runs every 500 pools and requires outputs to agree within 0.001.

## Results

| Split | Incumbent top-1 | With set9 | Paired gain (95% CI) | Molecule-macro gain (95% CI) |
|---|---:|---:|---:|---:|
| Validation, out-of-fold (19,429) | 61.80% | 64.46% | +2.66 (+1.58 to +3.73) | +1.76 (+1.09 to +2.41) |
| Table 3, single frozen run (17,556) | 11,288 (64.30%) | **11,787 (67.14%)** | +2.84 (+1.21 to +4.62) | (+0.02 to +1.56) |

- Validation: the three folds chose weights 1.0, 1.5 and 1.5, and the frozen weight is 1.5. Top-5 rose from 81.23% to 83.25% and top-20 from 88.87% to 90.65%. There were 980 rescues and 470 losses.
- Table 3: top-5 was 14,923 (85.00%) and top-20 was 15,960 (90.91%). There were 1,095 rescues and 596 losses. The molecule-macro interval barely excludes zero, so most of the gain comes from molecules with many spectra.

## How to report it
Report the spectral system (64.30%) as the headline. Report set9 as an additive candidate-library prior, next to a spectrum-masked control of the whole system, which is still to be done: the full system with every spectral channel removed. Keep both of these separate from claims about fragmentation evidence.

Records: [validation](results/set9_incumbent_validation.json) · [Table 3](results/set9_incumbent_exact.json) · logs `results/set9_incumbent_*run.log`.
