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

SHA-256 of each file as committed (none of these files has changed since its first commit):

| File | SHA-256 |
|---|---|
| `test_fold_preregistration.json` | `856000f46d177a138e5defecd21621f4c15005c221b3680859fff0a11c676c46` |
| `test_fold.json` | `37f2b6bfca5930b5c720fa2fbeeaee12831125eec10d012176b106754950ab38` |
| `fresh_gnps_preregistration.json` | `a7145961bc51303c37869213a63fde7e2d9f979a02e86a84762de1330415fe0e` |
| `fresh_gnps.json` | `a9f644e37125704e43318d8d14d6d3a9282544b33b4fcd4e301fb9825ff70a13` |
| `test_fold_controls_preregistration.json` | `4f96fa001482781945e46b55ad5bfa24dad237b4473502a21e893efcfe9c825e` |
| `test_fold_controls.json` | `e4cde60ff387876d4e07f5ad3b0dde598a63446fb33e4f54ab77f347be407287` |
| `massbank_pubchem_preregistration.json` | `a93dd71419e44d28a0cd3ed6e229206f569fda69bad0d1d99443bbb5faa8dcd5` |
| `massbank_pubchem.json` | `4e57c8967aae71e5914546e16b71e9f7e53a706682e266025a8ad434b6224684` |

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
| Pre-registration of the first look (TwinCut against the ensemble, non-inferiority on MassBank and GNPS) | `external_looks/look1_preregistration.json` | `results/dl_external_look_preregistration.json` | `768e63d`, 2026-11-28 19:05:50 | `222f0f214485edf18c90302cfd3fa3cf65830673a69a4ed705a8150a7cb3d6f2` |
| The cascade frozen by its validation rule, before the first look | `external_looks/look1_frozen_rule.json` | `results/dl_simple_freeze.json` | `79385b7`, 2026-11-28 22:01:49 | `24f5b79beb66e2853599bb0c845e2a6565e9ec77c6a59a483a69f716fb720b10` |
| Amendment (timing only; systems and tests unchanged) | `external_looks/look1_preregistration_amendment1.json` | `results/dl_external_look_preregistration_amendment1.json` | `79c441c`, 2026-11-28 23:06:20 | `e49041787b8588cebc9ef42cd6fec9c5fc21c4358df2c20844b06cddf1fb51df` |
| Result of the first look | `external_looks/look1_result.json` | `results/dl_external_look.json` | `87cfeea`, 2026-11-28 23:07:24 | `627c9b68b88bce9d9a20cbfab38a7444917c9610ac18c816e225b46cb1ef4b78` |
| Pre-registration of the second look (eight-weight variant against the cascade, pooled per-molecule non-inferiority) | `external_looks/look2_preregistration.json` | `results/dl_external_look2_preregistration.json` | `5e306ab`, 2026-11-29 21:37:24 | `d213478a843784777d7ea4eb76882877e1aef28e727088e00d8603bea801d228` |
| Result of the second look (the variant failed; the cascade stayed) | `external_looks/look2_result.json` | `results/dl_external_look2.json` | `354c431`, 2026-11-29 21:38:12 | `678541e3afaf5978dfb2393bab450c8d7fa121983db5bcf18196146526d162dc` |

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

In `test_fold_controls.json` the field `chance_within_shortlist` (5.18%) does not zero the queries that lost the
reference; the corrected value is 4.76% (`test_chance` in `review2_checks.json`). The registration there describes the
uninformative input as list bit frequencies for both MIST channels; the code sets the balanced channel to its
list-only term instead. The file is kept as committed.

`results/review2_checks.json` was regenerated in `9ba98cb`, when the cascade was re-validated; its test-list values did not change.

## Analyses added for the referee report of 9 December 2026

All are further, non-registered looks at cohorts whose registered results were already known, including the
confirmatory fresh GNPS set and the test lists. They are exploratory, computed from stored frozen scores, fitted only
on validation, and change no model, fusion weight or registered result. The manuscript labels each as post hoc.

| Data | Analysis | Script, output | First commit |
|---|---|---|---|
| Validation, test lists, MassBank, GNPS, fresh GNPS | Cascade with a single-cut stage 2 (weights fitted on validation); per-molecule test Hit@1 | `scripts/revision_checks.py`, `results/revision_checks.json` (`single_cut_stage2`, `test_per_molecule`) | `0d331d6` |
| MassBank | Collision energy by recorded unit (normalised % vs eV) from the raw library strings | `scripts/revision_checks.py` (`massbank_energy`), `reference/massbank_collision_energy.tsv` | `0d331d6` |
| Validation reweighted to MassBank, GNPS, fresh GNPS | Kish effective sample size and bootstrap intervals over validation and external molecules | `scripts/revision_checks.py` (`reweighting`) | `0d331d6` |
| All cohorts | Hit@1 and shortlist recall by peak count and precursor m/z | `scripts/revision_checks.py` (`error_strata`) | `0d331d6` |
| All cohorts | Recalibrated confidence (Platt, logistic, retention-corrected; fitted on out-of-fold validation) | `scripts/revision_checks.py` (`calibration`) | `0d331d6` |
| Validation, MassBank, GNPS, fresh GNPS | Structure strata (rings, aromatic rings, Tanimoto to training); fresh-GNPS H1 contrast by similarity | `scripts/revision_chem.py`, `results/revision_chem.json` | `0d331d6` |
| Validation | Chance-match control with offset and integer-shifted decoy peaks | `scripts/chance_matches.py`, `results/chance_matches.json` | `0d331d6` |
| Validation | Learned background shares and carrier weights; scoring the s = 0 fallback at log beta | `scripts/forward_parameters.py`, `results/forward_parameters.json` | `0d331d6` |
| Validation | MIST similarities recomputed on nested sub-lists | `scripts/list_sensitivity.py`, `results/list_sensitivity.json` | `0d331d6` |
| MassBank, fresh GNPS | GLACIER in the stage-2 slot. Written plan `glacier_external_plan.json` committed in `104b987` (2026-12-09 23:52:35 IST, SHA-256 `a39893d23e2e9ab49a08f494255b72b703128365e268bb8c3ad92d8934ed2f9a`) before the first external GLACIER prediction | `scripts/glacier_external.py`, `results/glacier_external.json` | see git log |
