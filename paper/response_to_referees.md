# Response to the referee report of 9 December 2026

We thank the referee for a careful and constructive report. Every number added to the manuscript was recomputed from the stored, frozen scores by a script in the repository (`scripts/revision_checks.py`, `revision_chem.py`, `chance_matches.py`, `forward_parameters.py`, `list_sensitivity.py`, `glacier_external.py`). All new analyses of the test lists, MassBank, the earlier GNPS sample and the confirmatory fresh GNPS set are further looks at data whose registered results were already known. The manuscript labels each one post hoc or exploratory, and `results/PREREGISTRATIONS.md` lists them with their commits. No model, fusion weight or registered result changed.

Below, the referee's points are summarised in italics, followed by our response and the location of the change.

## M1. No independent comparator on the external cohorts; novelty

*Request: swap at least two independent forward models into the stage-2 slot on MassBank and fresh GNPS; report MIST + forward + GLACIER; add a MIST + PubChem-order fusion on the test lists; recast the novelty claim against CFM-ID, MetFrag/MetFusion and ICEBERG.*

- **GLACIER in the stage-2 slot.** We wrote a plan before any external GLACIER prediction was made (`results/glacier_external_plan.json`, commit `104b987`). Every system reranks TwinCut's frozen stage-1 shortlists, all fused weights were fitted on validation only, and the results are exploratory (new subsection and Table 6; `results/glacier_external.json`). The predictions for the full MassBank and full fresh GNPS shortlists came from a GPU run (8.6 min), so the planned subset fallback was not needed. An independent laptop CPU run on MassBank agreed with it to a mean absolute difference of 0.0006 in similarity.

  | Stage 2 (Hit@1 %, per molecule in parentheses) | MassBank | Fresh GNPS |
  |---|---|---|
  | MIST + single-cut | 39.73 (38.62) | 46.65 (50.73) |
  | GLACIER alone | 33.09 (28.22) | 45.34 (47.83) |
  | MIST + GLACIER | 42.71 (38.13) | 51.14 (53.81) |
  | MIST + two-cut (TwinCut) | 40.89 (39.60) | 49.96 (53.33) |
  | MIST + two-cut + GLACIER | 44.87 (40.15) | 54.32 (57.57) |

  - **TwinCut minus MIST + GLACIER:**
    - MassBank: −1.81 per spectrum (−4.74 to 1.40), +1.47 per molecule (−0.95 to 4.03).
    - Fresh GNPS: −1.18 per spectrum (−2.42 to 0.00), −0.48 per molecule (−1.77 to 0.79).
  - **Adding GLACIER to TwinCut:**
    - MassBank: +3.98 per spectrum (2.01 to 6.01).
    - Fresh GNPS: +4.36 per spectrum (3.36 to 5.35), +4.24 per molecule (3.20 to 5.32).

  The referee's concern is therefore partly borne out. The two-cut network is not better than an existing forward model in the same slot; the two are interchangeable within the uncertainty and complementary when combined. The Abstract, Limits and Conclusions now say this. The released model is unchanged and does not include GLACIER.
- **ICEBERG, FraGNNet and CFM-ID.** We could not run a second independent model within the compute available for this revision. ICEBERG and FraGNNet would need retraining or GPU inference on about 0.4 million shortlisted candidate–spectrum pairs. We state in the Introduction that CFM-ID, MetFrag and MetFusion were not rerun on our lists.
- **MIST + PubChem-order fusion on the test lists.** This is not possible from the stored score bundles, which keep the target in the first column and do not preserve MassSpecGym's original candidate order. We have not added it.
- **Novelty.** The Introduction now positions TwinCut against MetFusion (fusion of in silico fragmentation with library evidence), competitive fragmentation modelling (Allen et al. 2015), SIRIUS 4 and COSMIC. We narrow the claim to a learned, graph-conditioned rate per admissible single- or two-bond cut, fused listwise with fingerprint similarities and evaluated with interventions and a preregistered external comparison.

## M2. The headline effect is validation-only

- **Single-cut stage 2 on every cohort.** Table 3 has a new "single-cut cascade" row and a test column. Its stage-2 weights were fitted on validation exactly as the frozen stage 2 was. Refitting the two-cut stage 2 with the same code reproduces the frozen weights to 1e-6.

  | Cohort | Two-cut − single-cut stage 2, per spectrum (95% CI) | Per molecule (95% CI) |
  |---|---|---|
  | Test | +3.98 (3.05 to 4.92) | +5.58 (4.69 to 6.42) |
  | Earlier GNPS | +2.98 (2.11 to 3.92) | +2.65 (1.76 to 3.60) |
  | Fresh GNPS | +3.31 (2.37 to 4.28) | +2.60 (1.63 to 3.60) |
  | MassBank | +1.16 (−1.35 to 3.84) | +0.98 (−0.93 to 2.88) |

  The referee's inference is confirmed: a single-cut stage 2 does not improve on stage 1. On validation it scores 48.90% with seed 1051 and 49.02% with three seeds, against 48.99% for stage 1. Externally it is 0.45 to 0.63 points below stage 1.
- **Abstract.** The Abstract now says the 2.32-point effect is on the development fold, and it reports the external contrasts. The Conclusions say the same.

## M3. The MassBank deficit

- **(i) Collision-energy units.** We parsed the raw MassBank energy strings (`reference/massbank_collision_energy.tsv`).
  - Units by instrument: Orbitrap records mostly give normalised energy in %, up to 180%. Q-TOF records mostly give eV.
  - The model's highest bin mixes 667 % records, 253 eV records and 215 records with no unit.
  - Re-binned by instrument and unit:
    - Orbitrap, normalised energy: Hit@1 is 43.1%, 58.3% and 48.8% below 100%, but 22.7% at 100% and above, with recall 66.0%.
    - Q-TOF, eV: Hit@1 falls from 52.4% below 16 eV to 27.4% at 51 eV and above.
    - Orbitrap records in eV score 12.1%, and Q-TOF records with no unit score 30.4%.

  Methods now states that the condition bins use the recorded number without unit conversion.
- **(ii) Reweighting.** Every reweighted estimate now has a Kish effective sample size and a 500-resample bootstrap interval over validation and external molecules.
  - With instrument and energy cells, the effective sizes are 282 (MassBank), 122 (GNPS) and 119 (fresh GNPS), and the intervals are wide. For example, TwinCut under GNPS weights is 40.47% (29.9 to 55.1).
  - We say so in the text and treat the reweighting as uninformative about the sign of the TwinCut–ensemble difference.
- **(iii) Error analysis.**
  - Peak count: on validation, spectra with fewer than five peaks score 32.1% with 70.8% recall, against 63.4% and 91.6% with 20 to 39 peaks (Limits section).
  - Structure strata (`results/revision_chem.json`): on MassBank the two-cut contrast is largest for targets with four or more rings, at +9.02 points (2.9 to 16.8).
  - Not done: ClassyFire superclasses, and the fraction of intensity explained within 5σ.
- **(iv) Abstract.** The Abstract now states that every system, including MIST alone, scores 7 to 11 points lower on MassBank than on validation.

## M4. Chance matches and chemical justification

- **Hypothesis load and coverage** (new subsection "Are the two-cut matches better than chance?").
  - Hypothesis masses per candidate: 67 single-cut and 323 with two cuts.
  - m/z coverage within 5σ: 0.50% for single cuts and 2.13% for the union. Within 2σ: 0.20% and 0.92%.
- **Decoy-peak control.** We used two decoys on 1,500 seeded validation queries: a random ±0.3 to 0.7 Da offset, and a random whole-number shift of 3 to 15 Da that preserves the mass-defect band.
  - Two-cut network alone: it ranks the target first among finalists in 47.4% of queries on measured peaks, 5.8% on offset decoys and 6.4% on integer decoys. The random-order expectation is 5.7%.
  - Stage-2 cascade: 64.60% measured, 50.96% and 50.79% on the two decoys, and 51.02% with fingerprints only. Measured minus offset is +13.65 points (10.91 to 16.39).
- **Figure 3.** The text now reports the tie within 2σ (6 vs 6) and the integer-shift null level: 3.6 matches for the reference and 4.1 for the rival, within 5σ.
- **Learned β_c and ρ_c.** These are reported in the text, with all conditions and seeds in `results/forward_parameters.json`.
  - ρ_c moved from its initial 0.75 to 0.52–0.53 (single cut) and 0.35–0.38 (two cut). The Na⁺-retaining branch therefore carries most of the weight after two-cut training, consistent with the referee's chemical expectation.
- **s = 0 fallback.**
  - These candidates occupy 4.1% of validation shortlist slots and include 0.09% of targets.
  - Scoring them at log β_c changes stage-1 Hit@1 by +0.06 points (−0.01 to 0.14) and recall by +0.07 (Methods).
- **Not done:**
  - Further neutral losses (NH₃, CO, CO₂ and others) and odd-electron two-cut products would need retraining. We name them as limits of the hypothesis set.
  - An Orbitrap-specific σ was not tested.
- **Uniform density.** Methods now states that W is on the raw m/z scale, overstates the support by about 23 Da for [M+Na]⁺, and is constant within a list.

## M5. List dependence

- **Nested sub-lists.** On 1,000 seeded 256-candidate validation queries, we recomputed both MIST similarities on nested sub-lists.
  - Stage 1 (64, 16 and 5 candidates): the top candidate is unchanged in 96.4%, 95.5% and 96.7% of queries. Hit@1 changes by −1.30, −2.40 and −2.70 points against ranking the same sub-list with its full-list scores.
  - Stage 2 (16, 8 and 5 candidates): the top candidate is unchanged in 94.9%, 94.4% and 94.0% of queries. Median Kendall τ is 0.90 to 1.0. Full numbers are in `results/list_sensitivity.json`.
- **Not done:** recomputation on the PubChem-rebuilt lists, and a fully recomputed decoy audit. The flip rate between the MassBank and MassBank-PubChem lists needs per-spectrum outcomes on the PubChem lists, which are not in the stored bundles.

## M6. Confidence

- **Calibration maps.** We fitted three maps on out-of-fold validation: Platt scaling, a logistic model on margin, retention and entropy features, and a retention-corrected score. Each was applied unchanged to the external cohorts. We report ECE, Brier score and overconfidence with bootstrap intervals (`results/revision_checks.json`, `calibration`).
  - On validation the raw score is underconfident: −5.8 points, ECE 7.5.
  - The validation maps transfer poorly. Platt scaling raises MassBank ECE to 16.8.
  - The retention-corrected score lowers MassBank ECE from 11.9 (8.1 to 16.3) to 6.8 (3.9 to 11.4), but leaves the GNPS samples at 4.5 to 4.9.
  - Removing shortlist misses reduces the overconfidence to 1.1 (GNPS), 0.6 (fresh GNPS) and 8.5 (MassBank).
- **Framing.** The Abstract and Conclusions now call the raw score a ranking index rather than a probability. COSMIC is cited.

## M7. Test-fold scoping

- **Molecule-weighted test results** are added: TwinCut 62.95%, stage 1 57.17%, MIST cosine 41.64%.
- **Test ensemble.** No per-spectrum test outcomes were archived for the ensemble or the seven-transform head (`reference/comparison_outcomes.npz`). Rebuilding the ensemble on the test lists would be a further look at a spent fold, so we explain the omission in Tables 3 and 5.
- **Tie convention.** This is now defined in Methods. On the test lists it affects one query, an 18-way tie (one hit against 1/18).
- **H1 by similarity.** The H1 effect is now stratified by maximum Tanimoto to training molecules and earlier external targets. The gain concentrates below 0.5 (+4.94 per molecule, 3.05 to 6.82). It is +1.45 (−0.15 to 3.10) from 0.5 to 0.8, and near zero above 0.8.
- **Table 4.** Not split. Its footnotes already give collision-energy handling and the tie convention.

## M8. Reproducibility

- **Full SHA-256 digests** are now printed for every registration and result file in `results/PREREGISTRATIONS.md`.
- **Public release.** Making the repository public, tagging a release and minting a Zenodo DOI are decisions for the authors before submission. `development_snapshot/` is tracked in the repository.

## Minor comments

- **Author block.** The placeholders remain for the authors to complete.
- **"others" in references.** The current build prints "et al.". The new references were added with full author lists where we verified them.
- **Missing citations.** Added: CFM (Allen et al. 2015), MetFusion (2013), SIRIUS 4 (2019), COSMIC (2022) and Scheubert et al. (2017).
- **Figure 4 caption.** Now says "dotted line".
- **Abstract units and random-order expectation.** The Abstract and Results both use spectra. The 3.19% random-order expectation now sits next to the 4.34% uninformative-input result.
- **Three single-cut numbers.** A one-line key now says which list and seed each one uses.
- **49.05%.** Both values are correct and simply coincide: 0.490457 for stage 1 with frozen full-validation weights, and 0.490465 for MIST + two-cut on MIST-ranked lists. The text says so.
- **Runtime.** Now in a table (Table 7), with a note that two-cut enumeration grows roughly with the square of the number of cuttable bonds.
- **Table 3.** Has the single-cut row and a test column. The caption explains the MassBank-PubChem dashes.
- **Figure 7.** Unchanged.
- **Three-cut result.** Removed from the Conclusions; it remains in Results as exploratory.
- **Fresh-GNPS exclusion counts.** Not yet added.
- **LLM disclosure.** The Acknowledgement now names the models used (Claude and ChatGPT).
