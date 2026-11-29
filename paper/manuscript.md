# A twelve-parameter fusion of fingerprint prediction and bond-cleavage likelihood for MS/MS structure retrieval

[Author names and affiliations]

## Abstract

Ranking candidate structures for a tandem mass spectrum is usually approached either by predicting a molecular fingerprint from the spectrum (inverse models) or by scoring how well each candidate's fragments explain the peaks (forward models). We combine the two in a deliberately small model. The inverse expert is the released MIST model; we use two similarity functions of its fingerprint posterior. The forward expert is a graph neural network with 0.2 million parameters that assigns a rate to every single-bond and two-bond cleavage of a candidate, mixes two charge carriers for sodium adducts, and returns the log-likelihood of the observed fragment masses. A two-stage listwise fusion with 12 fitted weights, one set per ion type, ranks the candidates. On the MassSpecGym formula-known retrieval task the model reaches 51.27% Hit@1 on validation (out of fold), against 38.49% for MIST with cosine scoring. On two external sets that share no molecule with MassSpecGym it reaches 40.89% on MassBank (2,536 spectra, 492 molecules) and 50.97% on GNPS (5,162 spectra, 1,777 molecules), against 31.07% and 34.27% for MIST with cosine scoring. It also outperforms a 40-weight ensemble of 20 channels that we built earlier: by 1.82 points molecule-averaged over both external sets (95% CI 0.84 to 2.86), although on MassBank alone the interval includes zero. Its accuracy falls to 7.97% when both experts read another molecule's spectrum (chance 5.08%), and it is unchanged by candidate order. Ablations show where the gain comes from. Allowing two-bond cleavages adds 2.20 points, whereas a peak-to-fragment attention model adds no significant gain once two-bond fragments are available. An eight-weight variant that tied the model on validation lost 2.35 points on the external sets.

## Introduction

Liquid chromatography-tandem mass spectrometry (LC-MS/MS) records thousands of fragmentation spectra per sample, and most of them remain unannotated. When the molecular formula is known, annotation reduces to ranking a list of isomeric candidate structures. Two families of methods address this ranking. Inverse methods learn a map from spectrum to a molecular fingerprint and compare it with each candidate: CSI:FingerID [3] and the formula-transformer MIST [4] are examples. Forward methods predict, for each candidate, which fragments it can produce and score the agreement with the measured peaks: MetFrag [5], CFM-ID [6], ICEBERG [7, 8] and FraGNNet [9] are examples.

MassSpecGym [1] made these methods comparable on a common benchmark, and a recent audit of the benchmark [2] showed how easily such comparisons are distorted. Candidate lists carry structure that a model can exploit without reading the spectrum: ranking candidates in PubChem's default order gives 49.98% Hit@1 on the formula-known test task, above the best compliant published model, MIST augmented with four million synthetic molecules, at 40.31% [2]. A credible result on this task therefore needs a model that uses the spectrum, controls that show it does, and an evaluation on data the model has never been tuned on.

We describe such a model and test it this way. It has two experts and twelve fitted fusion weights. The inverse expert is the released MIST checkpoint, used without retraining. The forward expert is a small graph network trained on MassSpecGym training spectra. It enumerates single- and two-bond cleavages of each candidate and turns them into a normalised likelihood of the observed fragment masses. We report out-of-fold validation results and two external sets built from MassBank [10] and GNPS [11], together with the controls and the negative results that shaped the model.

## Methods

### Task and data

Each query is an MS/MS spectrum with its precursor m/z, ion type ([M+H]+ or [M+Na]+), instrument and, when recorded, collision energy, together with a list of up to 256 candidate structures that share the molecular formula of the correct one. We use MassSpecGym v1.5 [1, 2] (Hugging Face revision 018a954) with its molecule-disjoint folds: 193,859 training spectra and 19,429 validation spectra (3,184 molecules, 4,737 of them [M+Na]+). Spectra keep the 60 most intense peaks between m/z 10 and 1,000, scaled to a maximum of one. Every weight, threshold and design choice in this paper was set on the training or validation folds. We do not report results on the MassSpecGym test fold, because during earlier development we scored many systems on it.

Two external sets test transfer. **MassBank** (release 2026.11) contributes 2,536 spectra of 492 molecules, almost all [M+H]+ (11 [M+Na]+ spectra). Records were kept if they were positive-mode ESI MS2 from Orbitrap or Q-TOF instruments, had a single neutral organic structure of at most 1,000 Da consistent with the recorded precursor m/z within max(0.01 Da, 20 ppm), and had a first InChIKey block absent from every MassSpecGym fold. Decoys are the MassSpecGym candidate-pool molecules with the same formula (at most 255, drawn with a fixed seed). **GNPS** (public library export of 27 November 2026) contributes 5,822 spectra of 1,989 molecules, selected with the same rules and balanced between molecules with and without an [M+Na]+ spectrum. GNPS decoys come from PubChem. Before scoring, we removed the 213 GNPS molecules that occur in the four-million-molecule set used to augment MIST. That left 5,162 spectra of 1,777 molecules, 1,461 of them [M+Na]+. The 107 MassBank molecules in that set were kept in the primary analysis and examined separately. No molecule occurs in both external sets. The repository lists every query identifier.

### Inverse expert

The released MIST model trained on MassSpecGym with four-million-molecule augmentation [2, 4] (Zenodo 10.5281/zenodo.23303289; 72.3 million parameters) predicts a posterior p over 4,096 Morgan fingerprint bits (radius 2, no chirality [12]). For each list we compute two similarities between p and each candidate fingerprint f:

- *balanced*: the sum over bits of f_b [logit p_b − logit q_b], where q_b is the Jeffreys-smoothed frequency of bit b in the candidate list;
- *whitened*: a ridge-regularised Mahalanobis similarity in the space of the list's own fingerprints. Bits are centred on the list frequency and scaled by (0.04 + q(1 − q))^(−1/4). The score is 2⟨p, f⟩_K − ⟨f, f⟩_K, where K is the inverse of the list Gram matrix plus a ridge of max(1, 0.65 × mean diagonal).

Both functions compare a candidate with the other candidates in its list, which the published cosine score does not do. Cosine similarity is kept as a baseline.

### Forward expert

For a candidate structure, every acyclic single bond is cut and either side may carry the charge. Each retained side yields hypotheses with a hydrogen shift of −1, 0 or +1 and, if the side carries a hydroxyl, an optional water loss. That gives 30 hypothesis kinds, defined by whether the atoms at the cut are carbon, whether the fragment contains nitrogen, the water loss and the hydrogen shift. Two-bond hypotheses are the connected pieces produced by cutting two acyclic single bonds, or one side of a ring opened at two bonds, with hydrogen shifts of −2, 0 or +2. They get 30 further kinds (route × five mass bands × shift).

A four-layer GIN with edge features [13] (width 96) embeds the atoms. Each hypothesis a gets the log rate T[c, kind_a] + u_c · b_a, where b_a is an 8-dimensional projection of the embeddings of the atoms on both sides of the cut and its kind, c is one of 20 acquisition conditions (ion type × Orbitrap or not × five collision-energy bins), and T is a kind-level rate table. T and the background share β_c (below) come from a model in which all hypotheses of one kind share a rate, fitted with the same objective for four epochs. Two-bond hypotheses have their own table and condition vectors, and sum the atom embeddings on each side of both cuts. Rates are normalised over all hypotheses lighter than the precursor window, so each candidate defines a mixture density over fragment masses. Each peak j of the spectrum, with sqrt-intensity weight w_j, has density

f_j = β_c + (1 − β_c) Σ_a softmax(log r)_a N(m_j; mass_a, σ_j) / U,

where σ_j = max(2.5 mDa, 12 ppm), U is a uniform density over the precursor window, and β_c is a learned background share for unexplained peaks. The candidate's score is Σ_j w_j log f_j, a log-likelihood ratio against the uniform background. For [M+Na]+ precursors each peak is a mixture of two carriers: the fragment either keeps Na+ or is protonated after loss of a sodium-containing neutral, with a learned per-condition weight. Adduct-aware fragment models such as ICEBERG also consider charge retention and charge migration from the adduct ion [8], so we do not claim this mixture as new.

The single-bond model has 184,680 parameters and the two-bond model 208,872. Training uses 22,721 panels, one per training molecule. Each panel contains the molecule's spectra, its measured same-formula isomers and two candidates drawn from the benchmark's formula-matched list. A step draws 64 panels and, for each, one spectrum, the target and up to five rivals. The loss is listwise cross-entropy at temperature 0.35, minus 0.35 times the target's mean log-likelihood. Optimisation uses AdamW (learning rate 10⁻³, weight decay 10⁻⁴) with 200 warm-up steps, cosine decay over 12 epochs and gradient clipping at 5. The per-bond corrections start at zero, so training begins from the rate table. Three single-bond seeds are averaged. The two-bond model starts from single-bond seed 1051 with its two-bond kinds two nats below the median single-bond rate. It trained in 54 min on seven CPU cores.

### Fusion and cascade

Stage 1 scores every candidate with three channels: MIST balanced and MIST whitened, each standardised within the list (centred, divided by the list RMS with a floor fitted on validation, clipped at ±6), and the raw single-bond log-likelihood. A linear softmax over the list, with one weight vector per ion type, gives 6 weights. Stage 2 re-scores each list's 32 best candidates with the same two MIST channels (standardised within the 32) and the raw two-bond log-likelihood, for 6 more weights. Exact ties at the 32nd position are broken by a fixed 10⁻⁶ noise draw. Weights are fitted by full-batch L-BFGS with an L2 penalty of 10⁻³, weighting each molecule's spectra so that it counts at most five times. The cascade was selected on validation from three pre-registered candidates: stage 1 alone with 4 or 6 weights, or the cascade.

### Evaluation

Hit@k credits ties fractionally: a target tied with t − 1 other candidates at the top earns 1/t. We report Hit@1 per spectrum and averaged per molecule. Intervals are 95% molecule-cluster bootstrap intervals (2,500 resamples). Contrasts between two systems are paired. Validation results are out of fold, from three molecule-grouped folds of the validation set (one fixed seed), so every validation spectrum is scored by a model fitted without its molecule. External results use the model refitted on all of validation and frozen before the external sets were scored.

The comparison ensemble is a 20-channel listwise ranker with 40 weights. It uses the same fusion recipe over seven MIST similarity transforms, the single-bond forward model and twelve hand-engineered spectral channels (fragment evidence, ion-response, fragment likelihood and intensity, a dual encoder and spectrum-analogue transfer). None of its channels reads the candidate list without the spectrum. The MIST seven-transform head (14 weights) fuses only the MIST channels.

### Controls

*Spectrum swap*: each validation spectrum is replaced by the spectrum of another molecule with the same ion type and the nearest precursor m/z. The list, its stage-1 shortlist and its target stay fixed, and either or both experts read the donor spectrum. *Candidate order*: every list is shuffled with three seeds and the whole cascade is rerun.

### Status of each analysis

The external evaluation of the cascade against the 40-weight ensemble was pre-registered and run once. Its primary criterion was non-inferiority within one point on each external set. The pooled analysis over both sets and all molecule-averaged external contrasts were defined after that look. The eight-weight variant was scored externally once, in a second pre-registered look. Validation results are exploratory: the validation fold was used to choose every component.

## Results

### Validation

Table 1 summarises validation accuracy. MIST with cosine scoring ranks the correct structure first for 38.49% of spectra, and the single-bond forward model alone for 30.37%. Stage 1 fuses the two experts with 6 weights and reaches 48.97%. The full cascade reaches 51.27% (95% CI 47.81 to 54.64) and 62.00% molecule-averaged. The stage-1 shortlist contains the correct structure for 83.38% of spectra. Two-bond cleavages are the active ingredient of stage 2. Replacing the two-bond model with the single-bond model in an otherwise identical stage 2 costs 2.20 points (CI 1.19 to 3.15). Against the 40-weight ensemble the cascade gains 0.75 points per spectrum (CI −0.54 to 2.02) and 2.97 points per molecule (CI 2.02 to 3.95). Sodium adducts remain the hard case: 30.67% against 57.91% for [M+H]+.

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

**Figure 1.** The two-expert cascade. MIST's fingerprint posterior gives two list-relative similarities; the forward model gives a fragment log-likelihood over single-bond (stage 1) and two-bond (stage 2) cleavages. Each stage is a listwise linear softmax with one weight vector per ion type.

### External sets

On both external sets the cascade ranks first among the systems tested (Table 2, Figure 2). It improves on MIST with cosine scoring by 9.83 points on MassBank (CI 6.30 to 13.78) and 16.70 points on GNPS (CI 15.04 to 18.39). Against the 40-weight ensemble it gains 0.95 points on MassBank (CI −1.59 to 3.65) and 3.53 points on GNPS (CI 2.36 to 4.67). The GNPS gain holds for both ion types: 60.85% against 56.85% for [M+H]+ and 25.94% against 23.61% for [M+Na]+. The pre-registered criterion, non-inferiority within one point on each set, is met on GNPS. On MassBank it is not met, because the interval (−1.59) is too wide with 492 molecules. Counting each molecule once, the gains are 1.16 points on MassBank (CI −0.96 to 3.23), 2.01 on GNPS (CI 0.83 to 3.14) and 1.82 over both sets (CI 0.84 to 2.86; defined after the look). Per spectrum, the pooled gain is 2.68 points (CI 1.51 to 3.90; Figure 3). Without the 107 MassBank molecules in MIST's augmentation set, the cascade scores 41.22% on the remaining 2,157 spectra, against 40.34% for the ensemble and 31.75% for MIST with cosine scoring.

**Table 2.** External Hit@1 (%), frozen models.

| System | Weights | MassBank | per molecule | GNPS | per molecule |
|---|---:|---:|---:|---:|---:|
| MIST, cosine | 0 | 31.07 | 30.64 | 34.27 | 38.64 |
| MIST seven-transform head | 14 | 33.65 | 34.29 | 34.60 | 38.86 |
| Stage 1 | 6 | 40.36 | 39.47 | 48.61 | 52.56 |
| **Two-expert cascade** | **12** | **40.89** | **39.60** | **50.97** | **54.56** |
| 20-channel ensemble | 40 | 39.95 | 38.45 | 47.44 | 52.56 |
| Eight-weight variant | 8 | 37.82 | 36.06 | 49.42 | 52.54 |

![Figure 2](figures/fig2_accuracy.png)

**Figure 2.** Hit@1 with 95% molecule-cluster bootstrap intervals on validation (out of fold) and the two external sets.

![Figure 3](figures/fig3_vs_stack.png)

**Figure 3.** Paired difference between the 12-weight cascade and the 40-weight ensemble, per spectrum and per molecule. The pooled analysis was defined after the external look.

### The model reads the spectrum and ignores candidate order

With the frozen weights (so in sample on validation), Hit@1 within the fixed shortlist is 51.28% with the matched spectrum. When both experts read a donor spectrum from another molecule it drops to 7.97%, near the 5.08% expected from ignoring the spectrum (Figure 4). Swapping the spectrum for only one expert gives 34.01% (forward expert swapped) or 39.13% (MIST swapped), so each expert contributes information the other lacks. Shuffling the candidate lists changes no Hit@1, Hit@5 or reciprocal-rank value on any set; scores move by less than 10⁻⁶. The only order-dependent step is the tie-break at the 32nd shortlist position. It decides membership for 4 to 5 validation targets and at most 1 external target per shuffle, and those changes did not alter any reported metric.

![Figure 4](figures/fig4_spectrum_swap.png)

**Figure 4.** Spectrum-swap control on validation, with the stage-1 shortlist held fixed and the frozen weights. The dashed line is the expected Hit@1 of a ranker that ignores the spectrum.

### What did not help

Several additions that looked promising were tested on validation and not adopted (Table 3). The largest was a learned peak-to-fragment cross-attention model: a transformer over the peaks, attention from each peak to the fragment hypotheses in its mass window, and a learned mass-error kernel. Alone on a 32-candidate shortlist it scored 37.32% against 30.04% for the single-bond model. Its ablations locate the gain (Figure 5). Without two-bond tokens it scored 30.43%, and the two-bond model without any attention scored 36.89%, so about 94% of its gain came from the two-bond hypotheses. In place of the two-bond model inside the cascade it added 0.46 points (CI −0.63 to 1.54). Retraining the two-bond model with ±1 H shifts on two-bond products added 0.16 points (CI −0.22 to 0.55). A calibrated per-bit MIST log-likelihood ratio scored 40.72% alone within the shortlist, more than either similarity we use (balanced 39.74%, whitened 36.94%), yet it lowered accuracy when it replaced the whitened similarity (−1.92, CI −3.39 to −0.46). Weighting peaks by intensity^0.25 instead of the square root added 0.18 points (CI −0.08 to 0.44), and entropy-based weighting [14] lost 0.32 (CI −0.64 to −0.03).

The clearest negative result is the eight-weight variant. It dropped the balanced similarity and the per-ion-type weights from stage 2 and tied the cascade on validation (51.45% against 51.27%). Scored once on the external sets, it lost 3.08 points on MassBank and 1.55 points on GNPS, and 2.35 points molecule-averaged over both sets (CI −3.13 to −1.61). A validation tie was not evidence that the removed components were redundant.

Within the forward model, the two-carrier mixture for sodium adducts was the only chemistry change that moved accuracy. Retraining the single-bond model with the Na+-retaining carrier alone lowered [M+Na]+ Hit@1 by 1.23 points on validation (CI 0.48 to 1.96) and by 1.37 points on GNPS (CI 0.27 to 2.58), measured inside the 20-channel ensemble.

**Table 3.** Ablations (validation unless stated; differences in points with 95% CI).

| Change | Effect |
|---|---|
| Two-bond → single-bond model in stage 2 | −2.20 (−3.15 to −1.19) |
| Drop stage 2 (stage 1 only) | −2.30 (−3.32 to −1.24) |
| Attention model in place of two-bond model | +0.46 (−0.63 to +1.54) |
| ±1 H shifts on two-bond products (retrained) | +0.16 (−0.22 to +0.55) |
| MIST log-likelihood ratio in place of whitened similarity (8-weight variant) | −1.92 (−3.39 to −0.46) |
| Peak weights intensity^0.25 | +0.18 (−0.08 to +0.44) |
| Eight-weight variant, external, per molecule | −2.35 (−3.13 to −1.61) |
| One charge carrier for [M+Na]+, [M+Na]+ spectra only | −1.23 (−1.96 to −0.48) |

![Figure 5](figures/fig5_forward_ablation.png)

**Figure 5.** Forward models alone on the same 32-candidate shortlist. Most of the attention model's gain over the single-bond model is already present in the two-bond model without attention.

## Discussion

A small model built from two complementary experts matched or beat a larger ensemble on data it was never tuned on. The two experts err differently. MIST reads substructures from formula-annotated peaks and was pretrained on millions of synthetic spectra; the forward model checks whether a candidate's bond cleavages explain the measured fragment masses. Each recovers part of the other's loss when its own input is swapped. The gain over the ensemble was larger on the external sets, and larger per molecule than per spectrum on validation. One reading is that the ensemble's twelve extra channels fit properties of the validation population, such as molecules with many spectra, rather than chemistry that transfers; we did not test this directly.

Most of the forward model's accuracy comes from which fragments it may consider, not from network capacity. Two-bond cleavages raised the share of fragment signal explained by the correct structure from 29.6% to 46.9%, and they carried nearly all the gain of the attention model. The same lesson held for sodium: only the second charge carrier, which changes the set of possible fragment masses, helped. Changes that re-weighted masses the model already considered did not.

The study has clear limits. Validation was used to choose every component, so validation numbers are optimistic and serve only for comparison within this paper. The external evaluation was run once per system, but its pooled and molecule-averaged analyses were defined afterwards. MassBank alone could not show non-inferiority to the ensemble, and its [M+Na]+ subset is too small to evaluate. Absolute accuracies differ between data sets, because candidate lists differ in length and source and the validation molecules are larger (median precursor m/z 413 against 251 and 287 externally). [M+Na]+ spectra remain hard (30.67% on validation), and fragments that need rearrangements or more than two cuts are outside the hypothesis set. Our numbers are not directly comparable with the published test-fold leaderboard [2], where MIST 4M-aug scores 40.31%, because we did not evaluate on that fold.

## Data and code availability

Code, trained forward models, the frozen fusion weights, the list of external query identifiers and the scripts that regenerate every table and figure are in the accompanying repository. MassSpecGym is available from Hugging Face (roman-bushuiev/MassSpecGym, revision 018a954) and the MIST checkpoint from Zenodo (10.5281/zenodo.23303289). External spectra come from MassBank (release 2026.11) and the GNPS public library. The assembled external query files will be deposited once their record-level licences have been checked.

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
