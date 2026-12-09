# Assessment of the suggested MassSpecGym architecture

The attachment suggests changing the rank loss, graph representation, fragmentation model, training corpus and available measurements. Only the loss change can be assessed with exactly the same learned features and candidate lists already scored. We ran that comparison. The reported 43.18% starting score belongs to the distributed v1.5 lists. The 72–98% projected top-five scores are hypotheses.

## Experiment performed

We kept the seven experts and the candidate-count-dependent linear ranker fixed. On each of the original three molecule-group validation folds, we fitted the cross-entropy weights on the other folds. We then used those weights to initialize 150 updates of a smooth top-one and top-five objective, with equal weights, a margin penalty, and a penalty for large changes from the initialization. The procedure used the same calibration sample as the original method. It tests a local version of the suggested loss, with a shorter annealing schedule. All values below use uniform tie resolution on out-of-fold predictions.

| Objective | Validation Hit@1 | Validation Hit@5 |
|---|---:|---:|
| Listwise cross-entropy | 41.59% | 60.22% |
| Smooth rank | 41.74% | 60.07% |
| Paired change, percentage points | +0.15 (95% interval −0.22 to +0.53) | −0.15 (−0.59 to +0.29) |

The intervals use 2,000 resamples of validation molecules. The frozen primary benchmark model retains its original weights. [Experiment](smoothrank_study.py) · [Measurements](results/smoothrank_validation.json)

## Which ideas hold up?

* **Peak-to-fragment matching** has a measurable ablation. On the distributed v1.5 lists, including bond-cut evidence improved the separately fitted comparison by 3.04 top-one points (paired 95% interval +1.18 to +4.96). Candidate-specific fragment tokens are a reasonable research extension. To make their masses meaningful, explicitly represent connected atom sets, ion type and hydrogen offsets. An atom alone rarely defines the mass of a product ion.
* **The soft-Laplacian mass formula fails a two-atom check.** For two bonded atoms of equal mass 12, each row of the heat kernel sums to one. Its dot product with [12, 12] equals 12 for every diffusion time and every symmetric edge weight. The intact two-atom component weighs 24. A mass-conserving model can score discrete, connected fragment hypotheses with learned weights instead. The current experiment already implements the discrete hypotheses.
* **The proposed forward reconstruction exposes the answer.** It gives the decoder the observed peak positions and representations containing their intensities, then asks it to reconstruct those intensities. A network could copy the observed signal and ignore the candidate. A test of forward prediction should hide the target peaks or generate the predicted spectrum from the molecule and acquisition settings, and measure whether swapping molecules degrades that prediction.
* **Cross-entropy already prioritizes strong competitors.** Its derivative with respect to a negative candidate's logit is that candidate's softmax probability. Direct top-k optimization still changes the objective. The measured comparison above gives the size of that change here.
* **Three-dimensional conformers raise a distinct scientific question.** In PaiNN, scalar channels are invariant and vector channels rotate with the input. The proposal reverses these descriptions. Scoring eight geometries per molecule also requires choosing the relevant ion and comparing against a matched 2D-only control. The benchmark scores connectivity using InChIKey-14, so correcting only stereochemical assignments would leave that metric unchanged. [PaiNN paper](https://proceedings.mlr.press/v139/schutt21a.html)
* **Extra measurements define another experiment.** The benchmark inputs used here supply formula, MS/MS and acquisition context. They do not supply a paired experimental retention time and collision cross section for every spectrum. Predicted values derived solely from the candidate are additional model features, not independent measurements of the unknown. The available metadata also do not justify assuming a particular collision gas and laboratory energy for every spectrum.

The defendable project contribution is a validation-trained ranking rule that tests candidate-specific fragmentation evidence on top of a published transformer. The ablations quantify which part helped. Neither the projected 90% accuracy nor a claim to have simulated the dissociation mechanism follows from these experiments.
