# Pre-registrations and their provenance

Every confirmatory or secondary look at held-out data listed in the tables below was written down before scoring. Later analyses of the same held-out data that were not pre-registered are listed at the end of this file. Each record below gives the
git commit that added the pre-registration and the commit that added the result. Times are commit times in IST. They
were recorded by git on the authors' machine and were not lodged with an external registry. Each file's
`"written"` field is an estimate typed by hand and is not reliable; the commit times are the record. For example,
the second external look's file says "written ~22:05 IST", but it was committed at 21:37:24 and its result at
21:38:12. Use the commit hashes and the SHA-256 digests to check the files. The digests are of the file bytes exactly as
committed (LF line endings); `.gitattributes` stops git from converting line endings for these files on checkout.

## In this repository

| Look | Pre-registration (commit, time) | Result (commit, time) |
|---|---|---|
| MassSpecGym test lists, frozen model, once | `test_fold_preregistration.json` (`d8c261a`, 2026-11-29 23:52:08) | `test_fold.json` (`10433dd`, 2026-11-30 00:00:23) |
| Fresh GNPS set, H1–H3 (confirmatory) | `fresh_gnps_preregistration.json` (`d5d6e5f`, 2026-11-30 00:01:07) | `fresh_gnps.json` (`3184721`, 01:07:44) |
| Test-list spectrum controls | `test_fold_controls_preregistration.json` (`96f7123`, 03:32:30) | `test_fold_controls.json` (`ca9b712`, 03:39:04) |
| MassBank with PubChem decoys (secondary) | `massbank_pubchem_preregistration.json` (`e0d4c71`, 11:37:15) | `massbank_pubchem.json` (`dcf8047`, 11:38:35) |

## First and second external looks (development repository)

These two looks ran in the development repository `ajayc-iima/massspecgym-fragment-reranking` (code archived in `development_snapshot/`), branch
`charge-site-chemistry`, before this repository existed. The files in `external_looks/` are verbatim copies taken
with `git show <commit>:<path>`. The development repository uses other names for the systems:

- `S*` / `S_star`: the TwinCut cascade.
- `S6_T2`: the 40-weight ensemble.
- `MIST7`: the MIST seven-transform head.
- `S-min`: the eight-weight variant.

| Step | File here | Source path | Commit, time | SHA-256 |
|---|---|---|---|---|
| Pre-registration of the first look (TwinCut against the ensemble, non-inferiority on MassBank and GNPS) | `external_looks/look1_preregistration.json` | `results/dl_external_look_preregistration.json` | `768e63d`, 2026-11-28 19:05:50 | `222f0f21…d6f2` |
| The cascade frozen by its validation rule, before the first look | `external_looks/look1_frozen_rule.json` | `results/dl_simple_freeze.json` | `79385b7`, 2026-11-28 22:01:49 | `24f5b79b…0b10` |
| Amendment (timing only; systems and tests unchanged) | `external_looks/look1_preregistration_amendment1.json` | `results/dl_external_look_preregistration_amendment1.json` | `79c441c`, 2026-11-28 23:06:20 | `e4904178…51df` |
| Result of the first look | `external_looks/look1_result.json` | `results/dl_external_look.json` | `87cfeea`, 2026-11-28 23:07:24 | `627c9b68…4b78` |
| Pre-registration of the second look (eight-weight variant against the cascade, pooled per-molecule non-inferiority) | `external_looks/look2_preregistration.json` | `results/dl_external_look2_preregistration.json` | `5e306ab`, 2026-11-29 21:37:24 | `d213478a…d228` |
| Result of the second look (the variant failed; the cascade stayed) | `external_looks/look2_result.json` | `results/dl_external_look2.json` | `354c431`, 2026-11-29 21:38:12 | `678541e3…62dc` |

The frozen record matches `models/fusion.json`: it has the same stage-1 weights and the same stage-2 floors. The
first look's TwinCut scores (MassBank 40.89%, GNPS 50.97%) are the ones `scripts/evaluate.py` regenerates. Earlier,
different systems of the development project had been scored on the same MassBank and GNPS spectra (26–27 November).
The fresh GNPS set was built afterwards. Its only confirmatory use is the pre-registered H1–H3.

## Analyses of held-out data that were not pre-registered

These were computed from the stored, frozen scores after the registered results above were known. None changed a
model, a fusion weight or a registered result, and none is confirmatory. The paper reports them as descriptive.

| Data | Analysis | Script, output | First commit |
|---|---|---|---|
| Test lists | Split by overlap with MIST's augmentation set (54.52% without the 175 overlapping spectra) | `scripts/review2_checks.py`, `results/review2_checks.json` (`test_overlap`) | `265e64d` |
| Test lists | Uninformative-input control on the fixed matched shortlists (12.09%, random order 4.76%); added after the registered controls | `scripts/review2_checks.py`, `results/review2_checks.json` (`uninformative_fixed_shortlist`) | `265e64d` |
| Test lists | Timing of the fusion step on stored scores; labels not used | `scripts/runtime_benchmark.py`, `results/runtime.json` | this commit |
| Fresh GNPS, GNPS, MassBank | Risk–coverage (selective prediction) | `scripts/selective.py`, `results/selective.json` | `ca9b712` |
| Fresh GNPS, GNPS, MassBank | Reliability bins | `scripts/selective.py`, `results/selective.json` (`reliability`) | this commit |
| Fresh GNPS, GNPS, MassBank | Masking MIST-augmentation decoys in the scored lists | `results/decoy_audit.json` | `265e64d` |
| Fresh GNPS, GNPS, MassBank | Precursor-mass and list-length distributions used to reweight validation | `scripts/review2_checks.py`, `results/review2_checks.json` (`reweighting`) | `265e64d` |
| Fresh GNPS, GNPS, MassBank | Hit@1 re-tabulation, target similarity to training molecules, covariate distributions for reweighting validation; MassBank instrument and collision-energy strata | `scripts/review3_checks.py`, `results/review3_checks.json` | this commit |

`results/review2_checks.json` was regenerated in `9ba98cb`, when the cascade was re-validated; its test-list values did not change.

