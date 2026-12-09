# Learning which fragment distinguishes two candidate structures

## Decision

Build one model that scores every candidate on the published formula-known lists. Predict the distribution of observable fragments given a molecular graph and the acquisition conditions. Train the model to assign more likelihood to the correct graph than to its most convincing same-formula rival. Report the contribution from candidate-library composition separately.

The frozen finalist9 model scored 11,174 of 17,556 spectra correctly. Its actual shortlist contains the target 15,436 times. At most 25 excluded targets could win through bounded changes to the finalist scores, even under favorable ties. Its ceiling with the candidate proposal and outsider scores frozen is 15,461 hits. The target for 90% is 15,801. The current task requires both new evidence comparisons and different search coverage.

## Decision rules for a six-week project

| Week | Work | Decision or deliverable |
|---|---|---|
| 1 | Lock train, development and independent evaluation manifests by connectivity, analogue family and source. Freeze candidate sets, exact sort convention, software versions and allowed metadata. Deduplicate reference-library spectra against evaluation molecules. | Record the incumbent, chance, a spectrum-blind library ranker and recall at each shortlist size. Reserve external labels before fitting. |
| 2 | Train a point-process spectral likelihood on official training acquisitions. Encode candidate graphs once. Use randomized candidate order, real instrument metadata or an explicit missing flag, fragment mass residuals, censoring, and a background peak model. | Compare target and wrong-isomer likelihoods on shared candidate panels. Benchmark actual examples/second and peak memory before allocating the rest of the GPU budget. |
| 3 | Train against chemically plausible wrong candidates. Compare raw high-resolution peaks with the compact inputs. Introduce latent fragment assignments, charge retention and alternative rearrangements. | Evaluate all nodes or cached fragments for every supplied candidate in the first pass. Require at least 98% development recall before introducing a 64-candidate expensive pass, and expand the pass or score everyone otherwise. |
| 4 | Add retrieval of spectra from distinct training analogues and atom-level conserved environments. Learn when a reference is transferable. | Compare at equal accelerator time with the week-three model. Include a no-reference control and a mass/adduct-matched wrong-molecule spectrum swap. |
| 5 | Lock the model, retrieval library, reference exclusion, candidate prior, baselines, and ensemble weights. Run a three-seed comparison. | Adopt the redesign if its gain is at least 3 percentage points on development, its paired molecule-bootstrap lower endpoint exceeds zero, and it improves the fixed-isomer-panel control. These are proposed research gates. They are not measured gains. |
| 6 | Evaluate the frozen system on the exact published task and independently sourced blinded isomers. | Report per-spectrum and per-molecule Hit@1, top-5/20, calibration, 95% paired intervals, net rescues/regressions, run cost, sparse-peak strata, acquisition strata and candidate-pool sensitivity. Publish a negative result if the gate fails. |

Budget a first allocation of 200 accelerator-hours. Divide this roughly into 20 hours for profiling and baselines, 100 for the simulator, 50 for retrieval and 30 for repetitions and evaluation. Re-estimate from a measured 1,000-query throughput test. Full billion-spectrum pretraining is a separate scaling project.

## Independent measurement track

Use reference standards in a dataset with real repeat measurements. Start each case with one spectrum. Predefine the feasible energy or MS³ actions and fix the measurement budget. Hide all follow-up outcomes until an action is selected. For offline replay, balance the available action menu across identities or report coverage and missingness by identity. Compare no action, random action, fixed second energy and expected-information-gain selection at equal cost. Group observations using physical sample provenance. Label-based grouping is permitted only for a diagnostic identified as such. Count all samples when measuring identification accuracy. Report abstention through separate accuracy–coverage curves.

A matched validation diagnostic on 453 measured isomers found 66.04% equal-molecule accuracy with one MIST-scored acquisition, 68.38% averaging two, and 69.54% using all available acquisitions. This benchmark has small shared isomer panels and uses the true standard identity to group measurements. It motivates testing targeted follow-ups and does not imply that repeats alone suffice.

## Numerical evidence

- [Shortlist and information audit](results/moonshot_shortlist_audit.json)
- [Data, identity and collision audit](results/moonshot_collision_audit.json)
- [Temperature calibration, repeated acquisitions and six-system routing](results/moonshot_information.json)
- [Reproduce calibration, repeat and routing checks](moonshot_information.py)
