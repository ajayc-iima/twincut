# A twelve-parameter fusion of fingerprint prediction and bond-cleavage likelihood for MS/MS structure retrieval

[Author names and affiliations]

## Abstract

Two kinds of model rank candidate structures for a tandem mass spectrum. Inverse models predict a molecular fingerprint from the spectrum; forward models score how well each candidate's fragments explain the peaks. We combine the two in a deliberately small model. The inverse expert is the released MIST model, and we use two similarity functions of its fingerprint posterior. The forward expert is a graph neural network with 0.2 million parameters. It assigns a rate to every single-bond and two-bond cleavage of a candidate, mixes two charge carriers for sodium adducts, and returns the log-likelihood of the observed fragment masses. A two-stage listwise fusion with 12 fitted weights, one set per ion type, ranks the candidates.

On the MassSpecGym formula-known retrieval benchmark, the model scored once on the official test lists reaches 54.53% Hit@1, against 40.31% for the best published model and 49.98% for a ranking that ignores the spectrum. On external data it reaches 40.89% on MassBank (492 molecules) and 50.97% on GNPS (1,777 molecules), against 31.07% and 34.27% for MIST with cosine scoring. A fresh GNPS set (1,771 molecules) was assembled and its tests pre-registered before any model was scored on it. On that set the model beats a 40-weight ensemble of 20 channels by 2.01 points per molecule (95% CI 0.87 to 3.17), including on [M+Na]+ spectra (2.58 points, CI 0.72 to 4.55). On the test lists, accuracy falls to 4.34% with an uninformative spectrum (random 3.19%) and to 7.91% when both experts read another molecule's spectrum, and candidate order has no effect. Allowing two-bond cleavages contributes 2.20 points. A peak-to-fragment attention model adds nothing significant once two-bond fragments are available, and an eight-weight variant that tied the model on validation lost 2.35 points externally.

## Introduction

Liquid chromatography-tandem mass spectrometry (LC-MS/MS) records thousands of fragmentation spectra per sample, and most remain unannotated. When the molecular formula is known, annotation reduces to ranking a list of isomeric candidate structures.

Two families of methods address this ranking. Inverse methods learn a map from spectrum to molecular fingerprint and compare it with each candidate; CSI:FingerID [3] and the formula transformer MIST [4] are examples. Forward methods predict which fragments each candidate can produce and score the agreement with the measured peaks; MetFrag [5], CFM-ID [6], ICEBERG [7, 8] and FraGNNet [9] are examples.

MassSpecGym [1] made these methods comparable, and a recent audit [2] showed how easily such comparisons are distorted. Candidate lists carry structure that a model can exploit without reading the spectrum. Ranking candidates in PubChem's default order gives 49.98% Hit@1 on the formula-known test lists, while the best compliant published model, MIST augmented with four million synthetic molecules, scores 40.31% [2]. A credible result therefore needs three things: a model that uses the spectrum, controls that show it does, and evaluation on data the model was never tuned on.

We describe a model built this way. It has two experts and twelve fitted fusion weights. The inverse expert is the released MIST checkpoint, used without retraining. The forward expert is a small graph network trained on MassSpecGym training spectra. It enumerates single- and two-bond cleavages of each candidate and turns them into a normalised likelihood of the observed fragment masses. We report out-of-fold validation results, a single pre-registered score on the official test lists, three external sets built from MassBank [10] and GNPS [11] (one of them assembled and pre-registered for confirmation), and the controls and negative results that shaped the model.

## Methods

### Task and data

Each query is an MS/MS spectrum with its precursor m/z, ion type ([M+H]+ or [M+Na]+), instrument and, when recorded, collision energy. It comes with a list of up to 256 candidate structures that share the correct structure's molecular formula. We use MassSpecGym v1.5 [1, 2] (Hugging Face revision 018a954) and its molecule-disjoint folds: 193,859 training spectra, 19,429 validation spectra (3,184 molecules, 4,737 [M+Na]+ spectra) and 17,556 test spectra (2,995 molecules). For the test fold we use the formula-based candidate lists of the published leaderboard [2]. Spectra keep the 60 most intense peaks between m/z 10 and 1,000, scaled to a maximum of one.

Every weight, threshold and design choice was set on the training and validation folds. The model was then frozen and scored once on the test lists (below).

### External sets

All three external sets apply the same filters:

- positive-mode ESI MS2 from Orbitrap or Q-TOF instruments;
- a single neutral organic structure of at most 1,000 Da, consistent with the recorded precursor m/z within max(0.01 Da, 20 ppm);
- at least one fragment peak;
- a first InChIKey block absent from every MassSpecGym fold.

MIST was augmented with four million molecules. We flag every external molecule in that set, matched by InChIKey block, before scoring. No molecule occurs in more than one external set. The repository lists every query identifier.

- **MassBank** (release 2026.11): 2,536 spectra of 492 molecules, almost all [M+H]+ (11 [M+Na]+ spectra). Decoys are MassSpecGym candidate-pool molecules with the same formula (at most 255, drawn with a fixed seed). Its 107 molecules in MIST's augmentation set were kept in the primary analysis and examined separately.
- **GNPS** (public library export of 27 November 2026): molecules balanced between those with and without an [M+Na]+ spectrum, with PubChem same-formula decoys. Its 213 molecules in MIST's augmentation set were removed before scoring, leaving 5,162 spectra of 1,777 molecules (1,461 [M+Na]+ spectra).
- **Fresh GNPS set:** built after all other analyses, with the same export, rules and decoy source, a new random seed, and every molecule of the two earlier sets excluded. The data, systems and hypotheses were pre-registered before the decoy lists were complete. Removing molecules in MIST's augmentation set (217) and spectra without decoys (18) left 5,074 spectra of 1,771 molecules, including 1,452 [M+Na]+ spectra of 859 molecules.

### Inverse expert

The released MIST model trained on MassSpecGym with four-million-molecule augmentation [2, 4] (Zenodo 10.5281/zenodo.23303289; 72.3 million parameters) predicts a posterior p over 4,096 Morgan fingerprint bits (radius 2, no chirality [12]). For each list we compute two similarities between p and each candidate fingerprint f:

- *balanced*: Σ_b f_b [logit p_b − logit q_b], where q_b is the Jeffreys-smoothed frequency of bit b in the candidate list;
- *whitened*: a ridge-regularised Mahalanobis similarity in the space of the list's own fingerprints. Bits are centred on the list frequency and scaled by (0.04 + q(1 − q))^(−1/4). The score is 2⟨p, f⟩_K − ⟨f, f⟩_K, where K is the inverse of the list Gram matrix plus a ridge of max(1, 0.65 × mean diagonal).

Both compare a candidate with the rest of its list, which the published cosine score does not do. Both also contain a term that does not depend on the spectrum (the −logit q and −⟨f, f⟩_K parts). The spectrum-swap control below bounds what such terms contribute. Cosine similarity is kept as a baseline.

### Forward expert

For a candidate structure, every acyclic single bond is cut, and either side may carry the charge. Each retained side gives hypotheses with a hydrogen shift of −1, 0 or +1 and, if the side carries a hydroxyl, an optional water loss. There are 30 hypothesis kinds, defined by whether the atoms at the cut are carbon, whether the fragment contains nitrogen, the water loss and the hydrogen shift. Two-bond hypotheses are the connected pieces left by cutting two acyclic single bonds, or one side of a ring opened at two bonds, with hydrogen shifts of −2, 0 or +2. They have 30 further kinds (route × five mass bands × shift).

A four-layer GIN with edge features [13] (width 96) embeds the atoms. Each hypothesis a gets the log rate T[c, kind_a] + u_c · b_a, where:

- b_a is an 8-dimensional projection of the embeddings of the atoms on both sides of the cut, together with the hypothesis kind;
- c is one of 20 acquisition conditions (ion type × Orbitrap or not × five collision-energy bins);
- T is a kind-level rate table.

T and the background share β_c (below) come from a simpler model in which all hypotheses of one kind share a rate, fitted with the same objective for four epochs. Two-bond hypotheses have their own table and condition vectors, and sum the atom embeddings on each side of both cuts. Rates are normalised over all hypotheses lighter than the precursor window, so each candidate defines a mixture density over fragment masses. Each peak j, with sqrt-intensity weight w_j, has density

f_j = β_c + (1 − β_c) Σ_a softmax(log r)_a N(m_j; mass_a, σ_j) / U,

where σ_j = max(2.5 mDa, 12 ppm) and U is a uniform density over the precursor window. The candidate's score is Σ_j w_j log f_j, a log-likelihood ratio against a uniform background. For [M+Na]+ precursors each peak mixes two carriers, with a learned per-condition weight: the fragment either keeps Na+ or is protonated after loss of a sodium-containing neutral. Adduct-aware fragment models such as ICEBERG also consider charge retention and charge migration from the adduct ion [8], so we do not claim this mixture as new.

The single-bond model has 184,680 parameters and the two-bond model 208,872. Training uses 22,721 panels, one per training molecule. A panel holds the molecule's spectra, its measured same-formula isomers and two candidates drawn from the benchmark's formula-matched list. Each step draws 64 panels and, for each panel, one spectrum, the target and up to five rivals. The loss is listwise cross-entropy at temperature 0.35, minus 0.35 times the target's mean log-likelihood. We train with AdamW (learning rate 10⁻³, weight decay 10⁻⁴), 200 warm-up steps, cosine decay over 12 epochs and gradient clipping at 5. The per-bond corrections start at zero, so training begins from the rate table. Three single-bond seeds are averaged. The two-bond model starts from single-bond seed 1051, with its two-bond kinds two nats below the median single-bond rate.

### Fusion and cascade

Stage 1 scores every candidate with three channels: MIST balanced and MIST whitened, each standardised within the list, and the raw single-bond log-likelihood. Standardising means centring, dividing by the list RMS (with a floor fitted on validation) and clipping at ±6. A linear softmax over the list with one weight vector per ion type gives 6 weights.

Stage 2 re-scores each list's 32 best candidates with the same two MIST channels, standardised within the 32, and the raw two-bond log-likelihood: 6 more weights. Exact ties at the 32nd position are broken by a fixed 10⁻⁶ noise draw.

Weights are fitted by full-batch L-BFGS with an L2 penalty of 10⁻³, and each molecule's spectra are weighted so that it counts at most five times. The cascade was selected on validation from three pre-registered candidates: stage 1 alone with 4 or 6 weights, or the full cascade.

### Comparison systems

The 40-weight ensemble is a 20-channel listwise ranker built with the same fusion recipe. Its channels are seven MIST similarity transforms, the single-bond forward model and twelve hand-engineered spectral channels: fragment evidence, ion-response features, fragment likelihood and intensity, a dual encoder and spectrum-analogue transfer. The MIST seven-transform head (14 weights) fuses only the MIST channels. Both were frozen on validation exactly as the cascade was.

### Evaluation

Hit@k credits ties fractionally: a target tied with t − 1 other candidates at the top earns 1/t. On the test lists we also report the leaderboard's own tie convention [2]. We report Hit@1 per spectrum and averaged per molecule, with 95% molecule-cluster bootstrap intervals and paired contrasts.

- **Validation:** results are out of fold over three molecule-grouped folds, so each validation spectrum is scored by a model fitted without its molecule.
- **External and test results:** these use the model refitted on all of validation and frozen.
- **Fresh GNPS set:** the pre-registered hypotheses were tested one-sided, with Holm correction:
  - H1: cascade minus ensemble, per molecule;
  - H2: cascade minus MIST cosine, per molecule;
  - H3: cascade minus ensemble on [M+Na]+ spectra, per molecule.

### Controls

- **Spectrum swap:** each validation spectrum is replaced by the spectrum of another molecule with the same ion type and the nearest precursor m/z. The list, its stage-1 shortlist and its target are kept, and either or both experts read the donor spectrum.
- **Candidate order:** every list is shuffled with three seeds and the cascade is rerun.

### Status of each analysis

- **Validation:** exploratory, because it was used to choose every component.
- **First external comparison** (cascade against ensemble on MassBank and GNPS): pre-registered and run once, with non-inferiority within one point on each set as the criterion. The pooled and molecule-averaged analyses of those two sets were defined after that look.
- **Fresh GNPS set:** built to test those post-hoc analyses prospectively; its hypotheses are confirmatory.
- **Test lists:** scored once with a pre-registered protocol. Earlier, different systems of this project were scored on these lists during development; the model reported here never was. One of its components, the single-bond forward model, was scored once inside one of those systems.

## Results

### Validation

Table 1 gives validation accuracy. MIST with cosine scoring ranks the correct structure first for 38.49% of spectra, and the single-bond forward model alone for 30.37%. Stage 1 fuses the two experts with 6 weights and reaches 48.97%. The full cascade reaches 51.27% (95% CI 47.81 to 54.64), or 62.00% per molecule, and its stage-1 shortlist contains the correct structure for 83.38% of spectra.

Two-bond cleavages are what stage 2 adds. Replacing the two-bond model with the single-bond model in an otherwise identical stage 2 costs 2.20 points (CI 1.19 to 3.15).

Against the 40-weight ensemble, the cascade gains 0.75 points per spectrum (CI −0.54 to 2.02) and 2.97 points per molecule (CI 2.02 to 3.95). Sodium adducts remain hard: 30.67% against 57.91% for [M+H]+.

Retrained from scratch with the released code, the two-bond model gave the same cascade accuracy within noise: 51.41% against 51.27% (CI −0.03 to 0.34).

**Table 1.** Validation Hit@1 (%), out of fold (19,429 spectra, 3,184 molecules).

| System | Weights | Hit@1 | Per molecule | [M+H]+ | [M+Na]+ |
|---|---:|---:|---:|---:|---:|
| MIST, cosine | 0 | 38.49 | 42.54 | 43.38 | 23.32 |
| Forward model alone (single-bond) | 0 | 30.37 | 44.52 | 34.64 | 17.11 |
| Stage 1 | 6 | 48.97 | 57.79 | 55.08 | 30.03 |
| Cascade with single-bond stage 2 | 12 | 49.07 | 57.27 | | |
| **Two-expert cascade** | **12** | **51.27** | **62.00** | **57.91** | **30.67** |
| 20-channel ensemble | 40 | 50.52 | 59.02 | 56.46 | 32.08 |

![Figure 1](figures/fig1_method.png)

**Figure 1.** The two-expert cascade. MIST's fingerprint posterior gives two list-relative similarities. The forward model gives a fragment log-likelihood over single-bond (stage 1) and two-bond (stage 2) cleavages. Each stage is a listwise linear softmax with one weight vector per ion type.

### MassSpecGym test lists

Scored once on the 17,556 test spectra with the leaderboard's formula-based lists, the cascade reaches 54.53% Hit@1 (CI 50.74 to 58.05). That is 9,575 correct (54.54%) under the leaderboard's tie convention. Hit@5 is 73.93% and Hit@20 84.15%. [M+H]+ spectra score 60.15% and [M+Na]+ spectra 31.92%.

On the same lists, MIST with cosine scoring reaches 40.23%, a paired gain for the cascade of 14.30 points (CI 12.34 to 16.25). Table 3 places the result on the published leaderboard [2]. Ranking candidates in PubChem's default order without the spectrum gives 49.98% [2]; our model does not use candidate order or any list-source information.

Pre-registered controls on the same lists show that the accuracy comes from the spectrum. With an uninformative spectrum (MIST posterior equal to each list's bit frequencies, and no peaks), the cascade scores 4.34%, against 3.19% for random ranking. When both experts read another molecule's spectrum, it scores 7.91%, against 5.18% for chance within the shortlist. Swapping only the forward expert's spectrum gives 35.99%; swapping only MIST's gives 42.13%. Because the project used this fold during earlier development (with other systems), we treat the test number as secondary and the external sets as the main evidence.

**Table 3.** Published Hit@1 on the formula-known MassSpecGym test lists (leaderboard of Liu et al. [2]) and this work.

| Method | Hit@1 (%) |
|---|---:|
| JESTR | 11.82 |
| MVP | 13.96 |
| FLARE | 22.66 |
| ICEBERG (imputed collision energies) | 36.18 |
| GLACIER (imputed collision energies) | 39.47 |
| MIST 4M-aug | 40.31 |
| PubChem default order, no spectrum | 49.98 |
| **This work** | **54.53** |

### External sets

The cascade ranks first among the systems tested on all three external sets (Table 2, Figure 2).

**MassBank and GNPS.** Against MIST with cosine scoring, the cascade gains 9.83 points on MassBank (CI 6.30 to 13.78) and 16.70 on GNPS (CI 15.04 to 18.39). Against the 40-weight ensemble it gains 0.95 points on MassBank (CI −1.59 to 3.65) and 3.53 on GNPS (CI 2.36 to 4.67). The pre-registered non-inferiority criterion was met on GNPS. On MassBank it was not met, because with 492 molecules the interval is too wide. Per molecule, the gains over the ensemble are 1.16 points on MassBank (CI −0.96 to 3.23) and 2.01 on GNPS (CI 0.83 to 3.14). Pooled over both sets the gain is 1.82 per molecule (CI 0.84 to 2.86), an analysis defined after the look. Without the 107 MassBank molecules in MIST's augmentation set, the cascade scores 41.22%, the ensemble 40.34% and MIST with cosine scoring 31.75%.

**Fresh GNPS set (confirmatory).** All three pre-registered hypotheses held after Holm correction (Figure 3):

- **H1.** The cascade beat the 40-weight ensemble by 2.01 points per molecule (95% CI 0.87 to 3.17; Holm-adjusted p = 0.0006) and by 3.41 points per spectrum (CI 2.26 to 4.59).
- **H2.** It beat MIST with cosine scoring by 15.23 points per molecule (CI 13.71 to 16.81).
- **H3.** On [M+Na]+ spectra it beat the ensemble by 2.58 points per molecule (CI 0.72 to 4.55; Holm-adjusted p = 0.005).

Absolute accuracies on this set (49.96%, against 46.55% for the ensemble) are close to those on the first GNPS set. The eight-weight variant also lost here (−1.96 points per molecule), a descriptive result that was not among the pre-registered hypotheses.

**Table 2.** External Hit@1 (%), frozen models; per-molecule values in parentheses.

| System | Weights | MassBank | GNPS | GNPS, fresh |
|---|---:|---:|---:|---:|
| MIST, cosine | 0 | 31.07 (30.64) | 34.27 (38.64) | 34.18 (38.09) |
| MIST seven-transform head | 14 | 33.65 (34.29) | 34.60 (38.86) | 35.22 (39.33) |
| Stage 1 | 6 | 40.36 (39.47) | 48.61 (52.56) | 47.10 (51.28) |
| **Two-expert cascade** | **12** | **40.89 (39.60)** | **50.97 (54.56)** | **49.96 (53.33)** |
| 20-channel ensemble | 40 | 39.95 (38.45) | 47.44 (52.56) | 46.55 (51.31) |
| Eight-weight variant | 8 | 37.82 (36.06) | 49.42 (52.54) | 48.32 (51.36) |

![Figure 2](figures/fig2_accuracy.png)

**Figure 2.** Hit@1 with 95% molecule-cluster bootstrap intervals on validation (out of fold) and the three external sets.

![Figure 3](figures/fig3_vs_stack.png)

**Figure 3.** Paired difference between the 12-weight cascade and the 40-weight ensemble, per spectrum and per molecule. The pooled MassBank + GNPS analysis was defined after the first external look; the fresh GNPS set tests it prospectively.

### Why accuracy differs between data sets

Accuracy is lower on the external sets than on validation. The sets differ in molecule size: the median precursor m/z is 505 on validation, against 271 on MassBank and 313 on both GNPS sets. Lists are also longer on the external sets (median 256 candidates, against 191 on validation). To check whether these two differences explain the gap, we reweighted validation spectra so that their joint distribution over five mass bands and four list-length bands matched each external set. The reweighted validation accuracy of the cascade is 57.07% for the MassBank mixture, 56.06% for GNPS and 56.34% for the fresh set. All three are well above the external accuracies, so size and list length do not explain the gap. The remaining differences lie in chemistry, decoy source and acquisition, which this design cannot separate. The cascade's advantage over the ensemble varies between bands; results/strata.json gives every band.

### The model reads the spectrum and ignores candidate order

With the frozen weights, Hit@1 within the fixed shortlist is 51.28% with the matched spectrum (in sample on validation). When both experts read a donor spectrum from another molecule, it drops to 7.97%, close to the 5.08% expected from a ranker that ignores the spectrum (Figure 4). In this control, the spectrum-independent parts of the two MIST similarities therefore contribute at most about three points. Swapping the spectrum for one expert only gives 34.01% (forward expert swapped) or 39.13% (MIST swapped), so each expert carries information the other lacks.

Shuffling the candidate lists changed no Hit@1, Hit@5 or reciprocal-rank value on any set, and scores moved by less than 10⁻⁶. The only order-dependent step is the tie-break at the 32nd shortlist position. It decided membership for 4 or 5 validation targets and at most one external target per shuffle, and changed no reported metric.

![Figure 4](figures/fig4_spectrum_swap.png)

**Figure 4.** Spectrum-swap control on validation, with the stage-1 shortlist held fixed and the frozen weights. The dashed line is the expected Hit@1 of a ranker that ignores the spectrum.

### Confidence

The fusion is a listwise softmax, so the probability of the top-ranked candidate is the model's own confidence. Ranked by it, the most confident 20% of fresh-set spectra are 95.1% correct and the most confident half 78.8% (Figure 6). MassBank is lower at every coverage (87.2% and 65.9%).

![Figure 6](figures/fig6_selective.png)

**Figure 6.** Accuracy among the most confident spectra on the external sets, frozen model.

### Data scaling

We retrained the single-bond forward model (seed 1051, same recipe) on 12.5%, 25% and 50% of the 22,721 training molecules. Alone on validation it scores 28.14%, 28.64% and 29.65%, against 29.82% with all of them. Inside stage 1 the scores are 47.64%, 48.16% and 48.47%, against 48.78% (Figure 7). Each doubling of training data adds about 0.4 points to the fused model, and the gain shrinks as data grows. By comparison, widening the hypothesis space from one to two bond cuts added 2.2 points. The kind-level rate table was fitted on all training data in every run, so the curve measures only the network's per-bond corrections. At this scale, the forward expert is limited more by which fragments it can represent than by how many molecules it has seen.

![Figure 7](figures/fig7_scaling.png)

**Figure 7.** Validation Hit@1 of the single-bond forward model trained on 12.5–100% of the training molecules, alone and inside stage 1.

### What did not help

Several additions that looked promising were tested on validation and not adopted (Table 4).

The largest was a learned peak-to-fragment cross-attention model. It combined a transformer over the peaks, attention from each peak to the fragment hypotheses in its mass window, and a learned mass-error kernel. Alone on a 32-candidate shortlist it scored 37.32%, against 30.04% for the single-bond model. Its ablations locate the gain (Figure 5). Without two-bond tokens it scored 30.43%. The two-bond model without any attention scored 36.89%, so about 94% of the attention model's gain came from the two-bond hypotheses. Placed inside the cascade instead of the two-bond model, it added 0.46 points (CI −0.63 to 1.54).

Smaller changes did no better:

- **Hydrogen shifts:** retraining the two-bond model with ±1 H shifts on two-bond products added 0.16 points (CI −0.22 to 0.55).
- **MIST log-likelihood ratio:** a calibrated per-bit MIST log-likelihood ratio scored 40.72% alone within the shortlist, more than either similarity we use (balanced 39.74%, whitened 36.94%). Yet replacing the whitened similarity with it lowered accuracy (−1.92, CI −3.39 to −0.46).
- **Peak weighting:** weighting peaks by intensity^0.25 instead of the square root added 0.18 points (CI −0.08 to 0.44). Entropy-based weighting [14] lost 0.32 (CI −0.64 to −0.03).

The eight-weight variant dropped the balanced similarity and the per-ion-type weights from stage 2. It tied the cascade on validation (51.45% against 51.27%). Scored once on MassBank and GNPS, it lost 2.35 points per molecule (CI −3.13 to −1.61). A validation tie was not evidence that the removed components were redundant.

Within the forward model, only the two-carrier mixture for sodium adducts moved accuracy among the chemistry changes we tried. Retraining the single-bond model with the Na+-retaining carrier alone lowered [M+Na]+ Hit@1 by 1.23 points on validation (CI 0.48 to 1.96) and by 1.37 points on GNPS (CI 0.27 to 2.58), measured inside the 20-channel ensemble.

**Table 4.** Ablations (validation unless stated; differences in points with 95% CI).

| Change | Effect |
|---|---|
| Two-bond → single-bond model in stage 2 | −2.20 (−3.15 to −1.19) |
| Drop stage 2 (stage 1 only) | −2.30 (−3.32 to −1.24) |
| Attention model in place of two-bond model | +0.46 (−0.63 to +1.54) |
| ±1 H shifts on two-bond products (retrained) | +0.16 (−0.22 to +0.55) |
| MIST log-likelihood ratio in place of whitened similarity (8-weight variant) | −1.92 (−3.39 to −0.46) |
| Peak weights intensity^0.25 | +0.18 (−0.08 to +0.44) |
| Eight-weight variant, MassBank + GNPS, per molecule | −2.35 (−3.13 to −1.61) |
| One charge carrier for [M+Na]+, [M+Na]+ spectra only | −1.23 (−1.96 to −0.48) |

![Figure 5](figures/fig5_forward_ablation.png)

**Figure 5.** Forward models alone on the same 32-candidate shortlist. Most of the attention model's gain over the single-bond model is already present in the two-bond model without attention.

## Discussion

A small model built from two complementary experts matched or beat a larger ensemble on data it was never tuned on. On a fresh external set the advantage held as pre-registered, including for sodium adducts. The two experts err differently. MIST reads substructures from formula-annotated peaks and was pretrained on millions of synthetic spectra. The forward model checks whether a candidate's bond cleavages explain the measured fragment masses. When one expert's input is swapped for another molecule's spectrum, the other expert still recovers much of the accuracy.

Most of the forward model's accuracy comes from which fragments it may consider, not from network capacity. Two-bond cleavages raise the share of fragment signal explained by the correct structure from 29.6% to 46.9%, and they carried nearly all the gain of the attention model. Sodium told the same story. Only the second charge carrier, which changes which fragment masses are possible, helped; changes that re-weighted masses the model already considered did not.

Some limits remain:

- **Validation estimates.** Validation was used to choose every component, so validation numbers serve only for comparisons within this paper. The fresh external set and the single test-fold score are the unbiased estimates.
- **Lower external accuracy.** It is not explained by molecule size or list length. Our sets cannot separate chemistry, decoy source and acquisition, and MassBank has almost no [M+Na]+ spectra.
- **Sodium adducts.** [M+Na]+ spectra remain much harder than [M+H]+ on every set (26 to 32% against 41 to 61%).
- **Hypothesis coverage.** Fragments that need rearrangements or more than two bond cuts lie outside the hypothesis set.

## Data and code availability

The accompanying repository contains:

- the code and the trained forward models;
- the frozen fusion weights;
- the pre-registrations;
- the list of external query identifiers;
- scripts that regenerate every table and figure.

MassSpecGym is available from Hugging Face (roman-bushuiev/MassSpecGym, revision 018a954), and the MIST checkpoint from Zenodo (10.5281/zenodo.23303289). External spectra come from MassBank (release 2026.11) and the GNPS public library. The assembled external query files will be deposited once their record-level licences have been checked.

## References

1. Bushuiev, R. et al. MassSpecGym: a benchmark for the discovery and identification of molecules. *Advances in Neural Information Processing Systems 37*, Datasets and Benchmarks Track (2024). arXiv:2410.23326.
2. Liu, H. et al. MassSpecGym in the Wild: uncovering and correcting evaluation pitfalls in AI-driven molecule discovery. arXiv:2606.19624 (2026).
3. Dührkop, K., Shen, H., Meusel, M., Rousu, J. & Böcker, S. Searching molecular structure databases with tandem mass spectra using CSI:FingerID. *Proc. Natl Acad. Sci. USA* 112, 12580–12585 (2015).
4. Goldman, S. et al. Annotating metabolite mass spectra with domain-inspired chemical formula transformers. *Nat. Mach. Intell.* 5, 965–979 (2023).
5. Ruttkies, C., Schymanski, E. L., Wolf, S., Hollender, J. & Neumann, S. MetFrag relaunched: incorporating strategies beyond in silico fragmentation. *J. Cheminform.* 8, 3 (2016).
6. Wang, F. et al. CFM-ID 4.0: more accurate ESI-MS/MS spectral prediction and compound identification. *Anal. Chem.* 93, 11692–11700 (2021).
7. Goldman, S., Li, J. & Coley, C. W. Generating molecular fragmentation graphs with autoregressive neural networks. *Anal. Chem.* 96, 3419–3428 (2024).
8. Wang, R. et al. Neural spectral prediction for structure elucidation with tandem mass spectrometry. bioRxiv 10.1101/2025.05.28.656653 (2025).
9. Young, A. et al. FraGNNet: a deep probabilistic model for tandem mass spectrum prediction. *Transactions on Machine Learning Research* (2025). arXiv:2404.02360.
10. Horai, H. et al. MassBank: a public repository for sharing mass spectral data for life sciences. *J. Mass Spectrom.* 45, 703–714 (2010).
11. Wang, M. et al. Sharing and community curation of mass spectrometry data with Global Natural Products Social Molecular Networking. *Nat. Biotechnol.* 34, 828–837 (2016).
12. Rogers, D. & Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf. Model.* 50, 742–754 (2010).
13. Hu, W. et al. Strategies for pre-training graph neural networks. *International Conference on Learning Representations* (2020).
14. Li, Y. et al. Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification. *Nat. Methods* 18, 1524–1531 (2021).
