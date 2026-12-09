# Local execution protocol — 17 November 2026

The user has authorised full local implementation, downloads and sustained execution. This record supersedes the earlier GPU-hour execution assumptions. The chemistry task and official split remain unchanged.

## Hardware and resources

- Surface laptop: Snapdragon X Plus, eight CPU cores, approximately 16 GB RAM.
- Native ARM64 PyTorch 2.14.0+cpu; no CUDA device. CPU times will be reported as CPU wall-clock times, not GPU-hours.
- Isolated x64 Python/RDKit feature-generation runtime, with wheel checksums recorded; the system Python installation is unchanged.
- Official data download: 631.5 MB. Compact fingerprints cover all 5,524,727 distinct candidate/query structures. Full evaluation candidate sets contain 1–256 candidates.

## Primary question

Can shared recursive, candidate-conditioned attention improve formula-known molecular retrieval over feed-forward controls trained on the same data? A faster spectrum-to-fingerprint network will establish an operational reference and provide a useful performance diagnostic before the slower recursive runs.

## Evaluation policy

- Training: 194,119 spectra; validation: 19,429; test: 17,556. Preserve official folds.
- No test-set model selection. A selected checkpoint's SHA256 must be listed in a frozen selection manifest before the evaluator permits a test run.
- Candidate labels follow the official structure-derived two-dimensional InChIKey rule, not the separately supplied metadata identifier column. Record metadata discrepancies without deleting examples. Verify disjoint folds under both identity definitions.
- Use all candidates in validation and test. For CPU recursive training, sample at most 64 candidates per training example, retaining every positive and sampling remaining negatives without replacement. All architecture controls use the same sampler and training inputs. This is an explicit compute adaptation from the earlier full-candidate training proposal.
- Select checkpoints with a fixed 1,024-example validation subset, then compare finalists on full validation. The fixed subset uses random seed 20261117 and no test examples.
- Primary reported scores use top-k membership as in the official retrieval metric. Record exact score ties and a random-tie expectation separately, so degenerate fingerprints cannot silently benefit from candidate ordering.
- Pre-test metric audit: the TorchMetrics reference uses `torch.argsort(..., descending=True)[:k]`, whereas the initial implementation used `torch.topk`. The code now matches the reference operation. Re-scoring 13 saved full-validation prediction files changed zero per-spectrum Hit@1/@5/@20 values on these installed runtimes. Earlier checkpoint-selection logs retain the original implementation. The audit is saved as `results/metric_sort_audit.json`; the fusion result was also regenerated with the corrected operation. Exact ties remain position-sensitive, so the expected random-tie diagnostic is still essential.
- Report published reference scores separately from local reproductions. A compact DeepSets implementation must not be labelled a reproduction of the official much larger Fourier-feature network.

## Models

1. Binned fingerprint predictor: normalised mass and precursor-difference bins, a two-hidden-layer MLP, a 4,096-dimensional fingerprint head, cosine loss with a weighted BCE auxiliary term. This is a custom CPU-efficient reference, not the novel recursive model.
2. Compact DeepSets / peak-transformer fingerprint controls: shared peak features and fingerprint objective.
3. Candidate-conditioned transformer: shared four-round refinement, compared with one round and untied depth; sparse binary-fingerprint projection is mathematically equivalent to its dense linear layer, with output/gradient parity checked.

### Validation-guided implementation refinement

The Adreno GPU was successfully enabled through `torch-directml` in an isolated x64 Python runtime. Its numerical and gradient smoke checks are saved. Native CPU and DirectML pilot timings are recorded separately; overlapping exploratory runs are not used to claim a hardware-efficiency advantage.

The larger fingerprint reference includes the provided molecular formula and acquisition metadata. It reached 9.635% on full validation, versus 7.942% for the basic reference. Width and batch size also changed, so this comparison does not isolate a causal effect of metadata alone. Both were trained for 15 epochs and selected on the fixed validation subset.

A frozen snapshot of the larger reference is used as a starting ranking for the residual recursive experiment. Every round adds a learned correction to the fixed reference scores; its correction head starts at zero. The prior stays in evaluation mode and receives no gradients. The one-round and four-round controls use the same prior, peak inputs, candidate fingerprints, negative sampler and learning rate. The recursive model has 1,357,570 trainable parameters plus 3,456,000 frozen reference parameters. First pilots process 1,500 batches of 32 spectra (48,000 examples), then evaluate full candidate lists. This is a pilot, not a converged benchmark result.

A separate contrastive dual encoder is trained from scratch using the same allowed formula/acquisition information and 64 formula-matched training candidates. It is a stronger ranking-loss control, not itself the claimed novel architecture. All settings are saved before their respective training runs.

### Stronger-prior paired pilot, fixed before execution

The first fingerprint-prior pilots scored 12.229% (S1) and 11.256% (R4) on all 19,429 validation spectra. Recurrence lost this comparison. The contrastive reference's epoch-three snapshot scored 13.320% (12.590% under random tie resolution). These are validation results only.

The second paired pilot freezes `references/dual_epoch3.pt`. Its temperature is 8, selected from {0.5, 1, 2, 4, 8} by full-validation negative log likelihood; temperature scaling does not change the base ranking. The trainable candidate encoder starts from a copy of the frozen contrastive candidate encoder. The correction head starts at zero, and a trainable scalar calibrates the prior. Frozen parameters never receive gradients. Tests cover masked-score gradient finiteness, dense/sparse parity and CPU/DirectML parity.

Both S1 and R4 now use 64 log-spaced sine/cosine frequencies from 1 to 100,000 on m/z divided by 1,000. The shortest nominal period is 0.01 Da, compared with 1 Da in the initial pilot. This is a common representation change applied to both controls, not evidence for recurrence. Each model has 1,369,858 trainable and 1,119,617 frozen parameters. Settings: seed 17; AdamW 1e-4, weight decay .01, dropout .1, batch 32, at most 64 training candidates, 1,500 updates / 48,000 examples, constant learning rate, DirectML, two CPU threads. The queue and source archives fix these settings before execution. Full validation retains every candidate.

This paired pilot matches examples and optimizer updates, not wall-clock time. Actual times are reported, but concurrent CPU reference training prevents a controlled hardware-efficiency claim. The original three-seed, two-hour cluster experiment remains unexecuted; pilot results must not be described as that experiment.

Spectrum-shuffle diagnostics retain the query's known formula/acquisition metadata and precursor token while swapping spectral channels within 25-Da precursor-mass/adduct groups. They test spectral dependence, without falsely removing the supplied formula. Some small groups may remain unchanged and precursor-difference bins are inherited from the donor spectrum, so this is a diagnostic, not a realistic synthetic spectrum distribution.

### Supplementary spectral-dependence experiment, selected using validation only

The frozen contrastive reference scored 13.320% on validation and 10.314% when spectra were shuffled within mass/adduct groups while retaining query context. This substantial residual accuracy motivates a training comparison; it does not prove that every residual success is a shortcut, or that the difference alone measures causal chemical reasoning.

Two additional dual encoders share width 128, dropout .1, seed 17, AdamW 3e-4, batch 128, 64 training candidates and a fingerprint-prediction auxiliary loss with coefficient 1. The auxiliary term is cosine loss plus .2 BCE, using only training molecular fingerprints. Both runs stop after 3,000 updates (at most three epochs), with a 30-minute emergency cap; actual processed examples must be checked before calling the comparison sample-matched. This is a separate training-recipe experiment, not evidence for recurrent attention.

The control uses ordinary formula-matched database candidates. The experimental version adds up to four other labelled training molecules with the exact same molecular formula, appending within the 64-candidate cap or replacing sampled decoys. Such alternatives exist for 127,510 of 194,119 training spectra, across 3,942 formulas. All added molecules come from training labels; held-out spectra, labels and query molecules do not define this pool. A separate saved RNG preserves the original sampler's randomness. Positives are never replaced, and added molecules have a different two-dimensional InChIKey. Every validation/test candidate list remains unchanged.

The hypothesis is that confusing two molecules which both have experimental training spectra will encourage use of spectral evidence rather than common-molecule preferences. Compare full-validation accuracy and the same spectrum-shuffle diagnostic for both models; retain a negative finding if either accuracy or spectral dependence does not improve. These results cannot be advertised as proof of a novel hierarchical architecture. The queue fixes settings before either run starts.

An exploratory probability-mixture control may combine two independently evaluated models. Temperatures are selected from {.5, 1, 2, 4, 8} by validation NLL, followed by weights {0, .25, .5, .75, 1} selected by expected random-tie validation Hit@1. Fusion settings and all component hashes must be frozen before test evaluation. Fusion is a conventional control, not the proposed architectural novelty.

### Fixed finalization sequence

`finish_experiment.py` waits for the registered supplementary campaign to finish successfully. The fixed accuracy-selection pool contains nine checkpoints: both fingerprint references, contrastive epochs three and six, the earlier fingerprint-prior one-pass model, the contrastive-prior S1/R4 pair, and the two multitask/hard-negative models. It also considers two probability mixtures: epoch-six contrastive with the earlier one-pass model, and epoch-six contrastive with the hard-negative model. The first mixture reached 15.163% validation Hit@1 (14.427% expected random-tie); the second remains unknown until its components finish.

The primary accuracy system is the member of this fixed pool with the highest full-validation expected random-tie Hit@1. All component checkpoint hashes and both fusion configurations are frozen before test evaluation. The complete 17,556-spectrum test split is then evaluated for the fixed pool, followed by a spectral-shuffle diagnostic for the preselected accuracy system. The primary recurrence comparison remains R4 versus S1; the supplementary training comparison remains hard-negative versus multitask control. Selecting a different winner after reading test results is prohibited. The finalizer computes paired cluster statistics and writes reports; it does not declare a benchmark win or a completed scientific goal automatically.

Start with a 256-wide binned reference, seed 17, AdamW learning rate 3e-4, weight decay .01, batch 128, dropout .1 and BCE weight .2. A pilot run covers three epochs on the complete training split, followed by validation-only decisions. Record any changed settings as a new named run. Resume may extend a run, but cannot silently change its architecture or training recipe.

## Success and claims

The earlier plan's initial objective remains 15% held-out Hit Rate@1 and a clear improvement over local controls. Published 6.56% DeepSets+Fourier, 9.57% unaugmented MIST, 22.66% FLARE and stronger forward-model results are distinct reference points, not interchangeable definitions of state of the art. Beating one baseline must be named precisely. No result is claimed until actually evaluated, and no test-set failure will be used to tune the same held-out benchmark repeatedly.

## Implemented entry points

```text
python download_data.py
<isolated chemistry python> prepare_data.py --workers 4
python experiment.py train --name binned_pilot --model binned --width 256 --epochs 3
python experiment.py evaluate --checkpoint runs/<name>/best.pt --fold val --output results/<name>_val.json
```

The test command additionally requires `--selection` with a frozen checkpoint-hash list. Training writes configuration, per-epoch metrics, latest and best checkpoints, and a status record. All trained results must remain labelled validation until the final test evaluation.
