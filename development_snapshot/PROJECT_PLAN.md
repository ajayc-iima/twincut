# Candidate-Conditioned Recursive Transformers for Molecular Identification from Tandem Mass Spectra

**MS in AI deep-learning course project, Plaksha. Specification prepared 16 November 2026.**

**Decision:** study molecular identification on the formula-known retrieval task of MassSpecGym v1.5. Build a compact transformer that revisits spectral evidence while updating its candidate ranking. Compare one pass, four passes with shared weights, and four passes with independent weights. Allocate 28 single-GPU hours for the complete experiment campaign. This replaces the earlier 4,000-A100-hour PaiNN/Muon proposal as the recommended course project.

**Execution amendment, 17 November:** This is the original proposal, retained to make changes auditable. Real training has now been performed locally. `EXECUTION_PROTOCOL.md` records the implemented local campaign, including sampled training negatives, a frozen contrastive prior, additional mass frequencies and measured results. The original cluster budget and training schedule below were not executed. No held-out benchmark win has yet been established.

## 1. The chemistry problem

In tandem mass spectrometry (MS/MS), an ionised molecule fragments. The instrument records mass-to-charge ratios and signal intensities. These peaks contain information about molecular structure, but interpretation is ambiguous: different structures can have the same molecular formula, some fragments are missing, and fragmentation varies with measurement conditions.

**Input:** one measured spectrum, its precursor information, and a supplied list of candidate structures sharing the known molecular formula. **Output:** a ranking of those candidates, ideally placing the correct structure first. This is identification among supplied candidates, rather than discovering an unrestricted new molecule or predicting the formula.

MassSpecGym provides public spectrum–structure pairs, candidate lists, fixed splits and evaluation code. Its original dataset contains roughly 231,000 spectra. It is a NeurIPS 2024 benchmark, with both data and baseline code available. Use the current corrected v1.5 files and record their actual row counts after download. [Benchmark paper](https://arxiv.org/abs/2410.23326), [official repository](https://github.com/pluskal-lab/MassSpecGym), [data](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym).

This is suitable for the course because the labels already exist, the task is an understandable classification/ranking problem, and the architecture can be implemented directly in PyTorch. It teaches representation learning, attention, recurrence, loss design, optimisation and controlled evaluation within one coherent problem.

## 2. What exactly is being proposed?

**Hypothesis:** updating a continuous representation of the current candidate hypothesis and then revisiting the peaks will improve identification relative to a single pass, while reusing weights will require fewer parameters than an equally deep untied model.

A vision transformer turns image patches into tokens and learns their relationships. Here, each spectral peak becomes a token. Its numerical mass and intensity replace pixel-patch features. A candidate molecule receives a structural descriptor, then a learned embedding. Cross-attention lets candidate representations retrieve relevant spectral evidence. The model repeats this interaction four times with shared weights.

The model is inspired by iterative latent refinement and weight sharing in Tiny Recursive Models. It is a new project-specific implementation, not a reproduction of the original TRM training algorithm or evidence that puzzle-solving gains transfer to chemistry. [TRM paper](https://arxiv.org/abs/2510.04871).

The mechanism has a plausible advantage: a candidate hypothesis can influence which spectral evidence is useful on the next pass. It may also fail by reinforcing an early incorrect hypothesis. The one-pass, untied and no-feedback controls directly test these alternatives. Attention weights alone will not be interpreted as proven chemical explanations.

## 3. Novelty boundary and related work

| Existing work | What it already establishes | Distinction to test here |
|---|---|---|
| MassSpecGym DeepSets / fingerprint models | Spectrum-to-molecular-representation baselines | Explicit candidate-conditioned repeated refinement |
| FLARE | Fine-grained spectral–molecular alignment, drawing on vision–language learning | Shared recurrent updates of candidate beliefs and a latent workspace |
| TRM | Small networks with repeated latent refinement | Adaptation to a variable-sized molecular candidate set and continuous spectral inputs |
| Latent JEPA | Latent reasoning has already been applied to chemistry | A different supervised molecular-retrieval task and mechanism |

FLARE already transfers ideas from vision–language models into this chemistry task. Therefore, neither “a transformer for chemistry” nor “vision ideas applied to spectra” is a defensible novelty claim. [FLARE paper and code link](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873900/). Latent reasoning is also not new to chemistry in general. [Latent JEPA](https://arxiv.org/abs/2610.01947).

The proposed contribution is narrower: **testing a permutation-equivariant candidate-belief feedback loop with shared cross-attention updates for formula-conditioned MassSpecGym retrieval, under controlled compute.** Targeted searches on 16 November 2026 did not locate this exact design. Searches included MassSpecGym with recursive reasoning, recursive refinement and recurrent transformers, and mass spectrometry with iterative candidate refinement. Related iterative generation and rescoring systems do exist. This is a plausible research gap, not a certified first-ever claim. Do not write “never applied to chemistry” in the submission.

## 4. Frozen model specification

| Component | Fixed setting |
|---|---|
| Spectrum input | Official top-60-peak tokenisation plus precursor token; official intensity preprocessing |
| Peak features | Mass divided by 1,000; intensity; square-root intensity; 16 sine/cosine mass frequencies |
| Spectrum encoder | Two pre-normalised transformer blocks; width 128; four attention heads; FFN width 512 |
| Molecule input | Official 4,096-bit radius-2 Morgan fingerprint; no pretrained chemical encoder |
| Candidate encoder | 4,096 → 128 → 128 MLP with GELU and LayerNorm |
| Latent workspace | Eight learned 128-dimensional vectors |
| Repeated computation | Four refinement rounds, sharing one refinement block and scoring head |
| Refinement block | Latents attend to peaks plus current hypothesis; candidates attend to peaks plus updated latents |
| Score head | LayerNorm, 128 → 128 → 1 MLP |
| Regularisation | Dropout 0.1; AdamW weight decay 0.01; gradient clipping at norm 1 |
| Parameter count | Shared model: **1,357,569**; four-round untied control: **2,548,737** |

No candidate-index embeddings or peak-index embeddings are used. Mass itself carries numerical information, but arbitrary input ordering must not change the ranking. The initial candidate probabilities are uniform. No ground-truth candidate identifier enters the forward computation.

Let X denote encoded peaks, e_j the embedding of candidate j, z_t latent vectors, y_t,j candidate states and p_t,j candidate probabilities. Initialise y_0,j = e_j and p_0,j = 1/C. Each round computes:

```
h_t = sum_j p_t,j * y_t,j
z_(t+1) = latent_update(z_t, memory=[X, h_t])
y_(t+1),j = candidate_update(y_t,j, memory=[X, z_(t+1)])
s_(t+1),j = score(y_(t+1),j)
p_(t+1) = softmax(s_(t+1))
```

Both updates include cross-attention, residual connections and an MLP. The same update parameters are reused at each round. Backpropagation runs through all four rounds; this design uses neither adaptive halting nor TRM's complete original training procedure.

For one correct candidate j*, train with a listwise cross-entropy at every round:

`L = sum(t=1..4) [t/10] * [-log p_t(j*)]`.

The candidate descriptor is deliberately simple to isolate the recurrent mechanism. Fingerprint collisions can make some candidate pairs indistinguishable; measure this ceiling during preprocessing. A learned atom-level encoder is outside the fixed scope. It is not silently added if the first result disappoints.

## 5. Data pipeline and leakage controls

1. Pin the official repository commit and the Hugging Face data revision. Record versions, file hashes and preprocessing configuration before training.
2. Use `MassSpecGym1.5.tsv` and `molecules/MassSpecGym1.5_retrieval_candidates_formula.json`. The official loader selects the latter with `candidates_pth='bonus'`. Preserve the dataset's **fold column** for train/val/test; do not create a random spectrum split. [Official loader](https://github.com/pluskal-lab/MassSpecGym/blob/main/massspecgym/data/datasets.py), [split implementation](https://github.com/pluskal-lab/MassSpecGym/blob/main/massspecgym/data/data_module.py).
3. Use the official structure-identity matching and molecular transforms. Check that every query has its correct candidate. Log candidate-count distributions, missing fields and duplicate structural fingerprints.
4. Precompute and cache candidate fingerprints on CPU. Candidate structures supplied at inference are legitimate inputs. Held-out spectra and target labels must not be used for training, hard-negative selection or representation pretraining.
5. Use complete candidate sets for training, validation and test. Start at microbatch 8; if GPU memory is insufficient, halve to 4, 2 or 1 and use accumulation to retain effective batch 32. Never drop evaluation candidates to make the task easier.
6. Cache only deterministic transforms. Randomise candidate order during training as an additional check; preserve an inverse mapping for evaluation. Model correctness should not depend on this randomisation.
7. Use only training pairs, with no external pretrained checkpoints or synthetic spectra. Report the exact input regime, especially that the formula is supplied.
8. Keep the test set unused until model settings and comparisons are frozen. Spectrum-shuffle and candidate-order stress tests accompany final evaluation. Shuffle spectra within comparable precursor/adduct groups where possible, so the test does not merely exploit obviously incompatible masses.

## 6. Benchmarks and what “beat” means

Published audited reference results for **formula-known Hit Rate@1** are below. They are contextual reference values, not results reproduced by this project. Version, preprocessing and training-data comparability must be checked before making numerical superiority claims.

| Method | Hit Rate@1 |
|---|---:|
| DeepSets + Fourier features | 6.56% |
| MIST without augmentation | 9.57% |
| Nearest neighbour | 13.13% |
| FLARE | 22.66% |
| GLACIER forward-model retrieval | 39.47% |
| MIST with 4M augmentation | 40.31% |

The last method uses auxiliary data; the forward-model evaluation includes imputation of missing collision energies. These are different resource/input conditions. Candidate artifacts can inflate scores, which is why v1.5 and the official evaluator are used. [Audit, Table 3](https://arxiv.org/html/2606.19624v2).

**Primary research comparison:** shared four-round R4 versus one-pass S1, paired over seeds 17, 29 and 43, under the same two-hour per-run allocation. **Depth control:** untied four-round U4, using the same data, loss, width, rounds and training budget as R4. U4 has more parameters but approximately the same per-example computation; S1 has the same parameters as R4 but less per-example computation.

**Performance objectives, fixed before running:**

- Achieve at least **15% test Hit Rate@1** as an initial benchmark target.
- Improve by at least **2 absolute percentage points** over the strongest locally trained control, with a positive paired molecule-cluster confidence interval for the primary R4–S1 comparison.
- Treat **22.66%** as a stronger published reference to challenge. Exceeding it would not by itself establish overall state of the art.
- Claim a new best result only after a matched comparison to the strongest eligible methods. No such claim is made in advance.

The 15% and 2-point thresholds are project goals, not predictions. Failure to meet them still gives a conclusive answer to the registered hypothesis; it does not justify changing the task or reporting a weaker benchmark as the strongest one.

## 7. Training and experiment register

Use AdamW with betas (0.9, 0.999), weight decay 0.01 and effective batch 32. Pilot learning rates 1e-4 and 3e-4 on S1 and R4 for 30 minutes each. Select one common learning rate by the average validation Hit Rate@1 across the two architectures; break ties in favour of 1e-4. Keep it fixed for the main comparisons. No broad hyperparameter sweep.

Use a five-percent warm-up and cosine decay over the measured training-time allowance. Include validation and checkpoint overhead in each two-hour allocated run. Validate on a fixed, identifier-hash-selected 1,024-spectrum validation subset for checkpoint selection during runs; use the same subset for every method. Evaluate the selected checkpoints on full validation before freezing the final test analysis. Log actual training seconds, validation seconds, examples processed, optimisation steps and peak allocated GPU memory separately.

All main models use the same permitted input features. S1 uses a single refinement round and one cross-entropy term. U4 uses four independent refinement blocks and the same four-term loss as R4. This isolates parameter sharing from simply adding depth. Save R4 scores after rounds 1, 2, 3 and 4 to inspect improvements and reversals; do not choose the test-time round count using test scores.

| Experiment group | Runs and allocation | GPU-hour cap |
|---|---|---:|
| GPU compatibility, memory and throughput profiling | One hour total | 1 |
| Learning-rate pilot | S1/R4 × two rates × 0.5 h | 2 |
| Main comparison | S1/R4/U4 × three seeds × 2 h | 18 |
| Official DeepSets + Fourier baseline | Seed 17, two-hour run | 2 |
| Remove answer feedback | Seed 17, two-hour run | 2 |
| Full evaluation and stress tests | Fixed combined allowance | 2 |
| Technical recovery allowance | Unused unless a run fails | 1 |
| **Total** | | **28** |

The no-feedback ablation resets candidate states to their input embeddings and uses uniform candidate probabilities at every round; latent recurrence remains. It tests the proposed answer-feedback mechanism. It is one-seed exploratory evidence, not a statistically powered comparison. The official DeepSets run is likewise a resource-matched baseline, not a claim to reproduce a fully converged published score.

Budgets are **caps, not runtime forecasts**. The first hour determines actual throughput and memory. If two hours do not reach convergence, the final claim is explicitly about performance under this compute budget. Do not convert one hour of H200 time into one hour of RTX time in comparisons. Run all compared experiments on the same GPU slice type.

## 8. Evaluation and interpretation

Primary metric: the official spectrum-level Hit Rate@1. Secondary metrics: Hit Rate@5 and @20, parameter count, actual training GPU-hours, inference milliseconds per query and peak GPU memory. Evaluate identical query lists and complete candidate sets. Save per-query scores, candidate IDs, true molecular identity, seed and checkpoint identifier.

Show all three main-seed results, their mean and standard deviation. For the primary difference, average the paired per-spectrum differences over seeds, then bootstrap molecular identities with 2,000 resamples, retaining all spectra of a sampled molecule. Recompute the spectrum-weighted difference in each resample. This accounts for repeated spectra; it is a molecule-sampling interval conditional on the three trained seeds, not proof of stability across every possible training run. Three seeds do not justify claims of a powerful seed-level significance test.

Report performance by candidate-count quartile and by available peak-count quartile, with boundaries fixed from training data. Include a spectrum-shuffle check, a padding/order check, and an inference-latency comparison. These diagnostics distinguish actual spectral use from candidate priors, although no single diagnostic proves absence of shortcuts.

Interpret outcomes according to fixed rules:

| Outcome | Conclusion |
|---|---|
| R4 beats S1 and U4 | Evidence favouring the proposed recurrent mechanism under the tested budget |
| R4 beats S1 but not U4 | Repeated computation helps; superiority of weight sharing is unproven |
| R4 matches U4 with fewer parameters | Parameter-efficiency result, subject to measured latency |
| Removing feedback has no effect | Candidate-belief feedback is not supported as the source of improvement |
| Spectrum shuffling preserves most accuracy | Investigate candidate-prior learning before attributing gains to spectral reasoning |
| R4 loses | Report a negative result; do not expand the architecture search after seeing test results |

## 9. Plaksha execution plan

The public HPC guide lists four 24 GB and two 48 GB RTX PRO 6000 slices, plus two full H200 GPUs. The standard **course** tier lists one GPU per job, a four-hour job limit and 30 hours per month. The user's actual account association and available balance have not been inspected. This plan fits the published course-tier envelope without requiring an H200. [GPU guide](https://hpc.plaksha.edu.in/#gpu), [limits](https://hpc.plaksha.edu.in/#limits).

Use partition `rtx` with `--gres=gpu:1g.24gb:1`. Keep GPU jobs at two hours or less, apart from any explicitly documented administrative overhead. Use the supplied Python module and its PyTorch build; do not replace the cluster PyTorch package or overwrite CUDA_VISIBLE_DEVICES. Create a virtual environment with access to system packages and resolve additional dependencies without upgrading the cluster GPU stack. Cache data/checkpoints in scratch, and copy final checkpoints/configuration/results to home because scratch is not permanent storage. [Software and usage guidance](https://hpc.plaksha.edu.in/).

The included `smoke_test.sbatch` requests 15 minutes on one 24 GB slice and runs the synthetic prototype checks on CUDA. It is a smoke test, not a benchmark training script. No job has been submitted and no access to the user's HPC account has been attempted.

## 10. Six-week course schedule and finished deliverables

| Week | Work | Required completed output |
|---|---|---|
| 1 | Understand spectra/fingerprints, acquire and pin data, inspect splits, cache features | Dataset manifest, exploratory plots, invariant checks, functioning official baseline loader |
| 2 | Learn and implement attention, loss and the candidate scorer; profile GPU; run pilots | Verified S1 and R4 integration, recorded common learning rate and batch configuration |
| 3 | Run the nine fixed main comparisons | Nine checkpoint/configuration/log bundles |
| 4 | Run DeepSets and no-feedback control; freeze choices using validation | Eleven main/control result bundles and a frozen analysis specification |
| 5 | Run held-out evaluation, clustered intervals and error diagnostics | Results table, accuracy-vs-time plot, round-by-round plot, diagnostic case studies |
| 6 | Explain design and results; package reproducibility materials | Course report, presentation, executable environment manifest and prediction files |

The report should answer one question: **does repeated candidate-conditioned attention improve molecular identification, and is weight sharing useful at a fixed compute budget?** The final presentation should trace a single spectrum through tokens, attention, candidate updates and ranking, followed by the controlled comparison. The contribution is evaluated by the evidence, not by architecture size or the word “reasoning.”

## 11. What has actually been completed now

- Inspected Plaksha's published hardware, job limits and software guidance.
- Verified public data, current loader filenames, official split logic and retrieval score interface.
- Checked relevant literature and benchmark references; narrowed the novelty claim.
- Implemented the original 1.36M-parameter PyTorch model and its three architecture controls.
- Passed nine local synthetic checks, including full-size default forward/backward, order and padding behaviour, finite gradients, candidate packing and toy-batch memorisation. See `VERIFICATION.json`.
- Supplied an integration draft against the inspected MassSpecGym API and a cluster smoke-test job.

**Still to execute during the project:** download/cache the full dataset on the cluster, resolve the cluster-specific MassSpecGym environment, integration-test the adapter and train/evaluate the registered experiments. These are explicitly planned project work. Neither the adapter nor any HPC execution has been validated locally; the local machine has CPU-only PyTorch and lacks the full chemistry dependency stack.
