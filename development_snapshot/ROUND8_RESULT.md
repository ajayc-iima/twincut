# Identifying a molecule from its fragmentation spectrum

The frozen model identified **10,840 of 17,556 spectra correctly on its first choice (61.75%)**. That is **1,587 more** than the previous project model and **3,764 more** than the reproduced augmented MIST reference on the same published lists. [Exact results and paired intervals](results/round8_exact.json)

| Exact published test, 2,995 molecular identities | First | Top 5 | Top 20 |
|---|---:|---:|---:|
| Published augmented MIST | 40.31% | 58.87% | 73.02% |
| Previous project model | 52.71% | 69.69% | 81.41% |
| Previous model plus new spectral and acquisition components | 54.74% | 72.87% | 83.23% |
| Full model with the new candidate-library component | **61.75%** | **80.94%** | **88.99%** |
| New candidate-library component alone, spectrum hidden | 28.22% | 43.99% | 59.94% |

The full model corrected 2,159 former first-choice errors and displaced 572 formerly correct first choices. Its net gain was **9.04 percentage points**. The paired 95% interval was **+6.04 to +12.77 points** when resampling whole molecules. Giving each molecular identity equal weight reduced the first-choice gain to **3.57 points**. Official metrics weight each spectrum equally, so frequently measured molecules contribute more.

The spectral and acquisition changes added 357 correct first choices, a gain of 2.03 points with a paired 95% interval of +0.07 to +4.87. The new library component added a further 1,230, a gain of 7.01 points with an interval of +5.27 to +8.82. These are sequential additions to a fixed model. Other orders can give different contributions. The public test set was examined in earlier project rounds. These intervals describe this comparison of fixed models and do not capture all uncertainty from development.

The target appeared in the first ten places for 15,007 spectra and in the first fifty for 16,496. The shortest list covering 90% of targets now has **24 candidates**, down from 52. Achieving 90% first-choice accuracy would require 15,801 hits, **4,961 more** than this model achieved.

## Experiment

Given a measured tandem mass spectrum, a known molecular formula and up to 256 structures with that formula, the task is to rank the molecule that produced the spectrum first. Hit@5 and Hit@20 also count a success when the correct molecule is anywhere in the first five or twenty positions. The paper uses connectivity-level identity, so the experiment does not resolve stereochemistry. [Published protocol and Table 3](https://arxiv.org/html/2606.19624v2)

## Architecture and fitting

1. A neural network compares each pair of leading candidates using the molecular fingerprint bits on which the candidates disagree. A bit predicted confidently from the spectrum can support one rival even when the two overall fingerprint matches look similar. The network learned these decisions on molecule-grouped validation folds and was refitted on all validation groups for the published-pool evaluation. [Pairwise model](DISCORD8.md)
2. A second network predicts the distribution of measured product-ion masses, precursor losses and mass spacings between pairs of strong peaks. It conditions those predictions on the candidate fingerprint, adduct, instrument and collision-energy band. Its training data comprised 194,119 official training spectra, averaged into 62,518 structure–condition groups. A separate output estimates the observed adduct's propensity. The model scores every candidate against the measurement. [Forward model](ion_response8.py)
3. Another spectral encoder learns short bond paths and atom-pair fingerprints from training data. It compares these predictions with the top sixteen structures, including boundary ties. A precursor-only pass through the published MIST checkpoint also measures how much of its predicted fingerprint was already implied by the formula and acquisition metadata. The difference from the measured-spectrum prediction supplies another candidate score. [Topology model](ion8.py) · [Precursor comparison](peak_views8.py)
4. A gradient-boosted model learns from 4,000 sampled training-molecule candidate lists. It uses the distributions of pairwise fingerprint similarities, shared bits and rare bits across the list. It receives no spectrum, candidate identifier or original list position. We sort by fingerprint before reducing features and restore the supplied order for evaluation. This component measures how the supplied candidate library was assembled. [Library model](chem_neighbors8.py) · [Candidate construction, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Supplemental-Datasets_and_Benchmarks_Track.pdf)

All additions start from the previous 52.71% test ranker. That ranker already contains a structure prior. The comparison that omits the **new** library model therefore measures the incremental contribution of the spectral changes against the same starting system.

## Validation and controls

The effects below are cumulative. Uniform tie handling gives a tied correct answer its fractional expected credit. The validation set has 19,429 spectra and 3,184 distinct scored connectivity keys. We chose the weights here and froze them before computing the new official test metrics. The validation percentages include model selection. [Frozen weights, model hashes and selection curves](results/round8_freeze.json)

| Validation model | Uniform-tie Hit@1 |
|---|---:|
| Previous ranker | 47.91% |
| Add the learned pairwise comparisons | 49.29% |
| Add the predicted fragment, loss and spacing distributions | 50.02% |
| Add adduct propensity, topology and precursor contrast | 50.50% |
| Add candidate-library neighborhoods | 58.74% |

The released transformer cache holds at most ten assigned fragment peaks. An experimental second view retained strong anchors and added a total of 55,039 formula-compatible peak assignments across 10,346 validation spectra. Its incremental score received zero weight. A precursor-only implementation produced a byte-identical validation fragment-contrast matrix, so the production replay can skip the supplemental peak search. The train-only co-occurrence and canonical structure-string models also failed to improve the previous ranker in their validation sweeps.

For a chemistry control we built **219 shared isomer panels**, each containing two to nine distinct measured validation structures of one formula. Every spectrum of that formula saw exactly the same alternatives. Across 509 molecules and 4,571 spectra, giving every molecule equal weight, the spectrum-blind library model achieved **43.03%**, exactly the uniform-choice expectation by construction. MIST fingerprint matching achieved **65.84%**. Averaging its ordinary and extra-peak predictions gave **66.29%**. The paired molecule-bootstrap interval for that last difference was −0.88 to +1.76 percentage points. This diagnostic evaluates those three scorers on smaller, shared panels under a different protocol. [Control design and numerical results](results/round8_isomer_panel.json)

## Reproduce

On the existing project data cache, run this from the project directory. The driver restores the frozen checkpoints, builds any missing round-eight score matrices, applies the saved weights and evaluates the exact paper candidate lists.

```powershell
python run_round8.py
```

Use `python run_round8.py --rebuild-scores` to regenerate the component scores. A fresh machine first needs the MassSpecGym cache, augmented MIST probabilities and the prior round's exact-paper inputs. The driver can use the local RDKit interpreter or the path passed to `--rdkit-python`. This experiment ran locally on CPU. [Data preparation](REPRODUCE.md) · [Published-pool preparation](TABLE3_REFERENCE.md) · [Starting ranker](ROUND4_RESULT.md) · [Evaluation code](round8_evaluate.py)
