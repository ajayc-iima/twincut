# Which bond cuts distinguish same-formula molecules?

A measured fragment can discriminate between two candidate structures even when they have the same precursor mass. This experiment asks whether that evidence improves identification across a complete MassSpecGym candidate list and on panels where every candidate has an experimental spectrum.

## Single-bond model

Each candidate contributes both sides of every non-ring single-bond cleavage. The generator considers three hydrogen-transfer states and allows a secondary water-loss hypothesis when the retained component contains an OH group. Duplicate masses within a route class count once. A small neural network conditions the rates of 30 route classes and the background fraction on adduct, instrument and collision-energy bin. A Gaussian mass-error kernel assigns likelihood to nearby measured peaks. Normalization over possible product ions penalizes candidates that predict many unobserved mass positions. The uniform background handles unexplained peaks. This is an intensity-weighted conditional density of product-ion positions given the peak list. Peak counts, complete intensity distributions and arbitrary rearrangements would need additional models.

The training objective combines the observed spectrum's negative log likelihood with a listwise cross-entropy loss against same-formula rivals. The fit used 22,721 training identities with agreeing structure metadata. Each epoch sampled one measurement per identity and up to five rivals from measured isomers and real training candidate lists. Three independently initialized fits used four epochs each. Validation scoring used all 570,481 distinct candidate structures, covering 3,157,274 spectrum–candidate pairs. The existing peak cache retains up to 60 product peaks per spectrum. The dataset’s existing public test has been evaluated during earlier development.

| Validation measurement | Incumbent | With single-bond density |
|---|---:|---:|
| Full lists, top‑1 | 61.80% | 63.97% |
| Full lists, top‑5 | 81.23% | 84.17% |
| Full lists, top‑20 | 88.87% | 91.74% |
| At most two usable peaks, top‑1 | 47.32% | 48.65% |
| More than ten usable peaks, top‑1 | 65.66% | 68.66% |

All three molecule-held-out validation folds selected the same score weight. The paired top‑1 gain was 2.17 percentage points, with a molecule-cluster bootstrap 95% interval of +1.44 to +2.93 points. Individual model seeds at the common weight ranged from 63.96% to 64.10%. Fractional credit for score ties gave 818.375 rescues and 397 losses. The graph density on its own scored 25.34% top‑1 on the full lists. Its contribution depends on combining fragment evidence with the existing identification model. The measured single-bond scoring loop processed all pairs and three seeds in 42.8 seconds on the local CPU, excluding preprocessing and training. [Full validation results](results/graph_cut_validation.json)

The single-bond model placed the target in the first 64 positions for 96.75% of validation spectra. A 96-candidate shortlist reached 98.05%. The second fragmentation model scored all supplied candidates so the first-stage ordering could not exclude a candidate from evaluation.

The gain depends on whether the correct graph can explain a strong peak. In 6,709 validation spectra with competing candidates, no enumerated target fragment matched a peak at least 10% as intense as the strongest usable product ion. In this group the graph addition reduced top‑1 from 47.16% to 43.41%. At the other extreme, 1,104 spectra had a strong peak that only the target could explain under this model. Their top‑1 rose from 83.33% to 91.58%. These groups use the known answer for diagnosis. An identification system cannot select that favorable subset in advance. [Peak coverage and candidate specificity](results/graph_cut_evidence_audit.json)

## Two-bond model and benchmark protocol

The second generator enumerates connected products from two ring bonds or two acyclic bridges. A self-attention layer compares ten fragmentation routes per candidate, covering both cut types and five product-to-parent mass intervals. Each route carries counts of three hydrogen-transfer states. Their learned relative rates and an acquisition-conditioned background define a second spectral density. This model attends over fragment routes derived from the molecular graph. The training split, loss, three seeds, kernel and candidate coverage match the single-bond experiment.

Three validation folds grouped by molecule choose the second model’s weight over a fixed grid. The challenger uses the best full-validation weight when the grouped estimate improves over the single-bond result, and zero otherwise. Adoption requires a three-percentage-point development top‑1 gain, a positive paired lower confidence endpoint and improvement on shared measured-isomer panels. The week-six comparison reports one validation-selected challenger on the published Table 3 candidate lists regardless of the adoption decision.

The project reuses frozen incumbent scores, official Table 3 candidate ordering, connectivity labels and the authors’ sorting convention. New graph evidence uses the project’s v1.5 peak cache joined by spectrum ID. The authors’ released query JSON and this cache differ in peak selection for some IDs. The comparison therefore measures the effect of adding graph evidence to the existing pipeline on matched candidate lists. Earlier stages of this project have also used the public test. An independently collected test would be needed to establish external generalization.

## The chemistry control

All spectra for a given formula received the same panel of experimentally observed structures. The 219 panels covered 509 molecules and 4,571 spectra. Each molecule received equal weight. MIST cosine identified 65.84%, the graph model alone identified 70.15%, and their combination identified 71.15%. The paired gain over MIST was +5.31 points with a 95% interval of +2.91 to +7.73. When each spectrum received equal weight, the corresponding combined gain was smaller, from 57.35% to 58.69%.

For 2,977 spectra with a different measured isomer under the same adduct, instrument and energy bin, swapping in that isomer’s spectrum reduced graph-only molecule-balanced accuracy from 69.60% to 22.21%. On these queries’ full candidate lists, keeping the incumbent scores fixed and swapping only the graph input reduced the combined per-spectrum top‑1 from 63.79% to 52.67%. Both controls test whether the model responds to the measured ions. [Isomer and swap results](results/graph_cut_panel.json)

![Two candidate structures and the measured diagnostic product ion](figures/graph_cut_isomer.png)

For spectrum MassSpecGymID0212409, the peak at m/z 190.04355 changed the preferred C₁₃H₁₁N₃S₂ isomer. Cutting the orange bond and retaining the green atoms gives a product hypothesis at 190.04338. The closest enumerated single-bond hypothesis for the rival is 195.00447. This illustrates a possible fragmentation assignment. Confirming the reaction mechanism would require an independent measurement. The example was the first qualifying two-isomer rescue in formula-sorted order with a target mass match within 0.005 Da.

## Measured analogues and a second acquisition

For each measured candidate, the retrieval experiment selected eight fingerprint-nearest training structures per adduct and matched the acquisition conditions where available. A reference peak could transfer only through an identical rooted product or rooted neutral loss. The library comprised 22,721 training reference identities, disjoint from the validation panel. The combination reached 71.13% molecule-balanced top‑1 compared with 71.15% before retrieval. The paired interval for the difference was −0.90 to +0.74 points. [Retrieval results](results/graph_cut_retrieval_panel.json)

The acquisition replay included every validation isomer of an eligible formula and required all identities to share the same adduct, instrument and three measured energy settings. Starting at the lowest setting, the policy chose either the median or highest energy using the predicted information gain about candidate identity. The second spectrum became available after the choice. Known standard identities were used to group replicate scans. This is a retrospective two-acquisition experiment.

| Policy | Molecule-balanced top‑1 |
|---|---:|
| Initial scan only | 85.90% |
| One random follow-up | 86.47% |
| Fixed median energy | 89.29% |
| Fixed highest energy | 83.65% |
| Model-selected energy | 86.00% |

Only 76 of the 509 panel molecules qualified, across 37 formulas and 103 initial scans. The active-minus-random interval was −3.48 to +2.44 points. These figures describe the restricted multi-acquisition experiment. [Acquisition replay and eligible menus](results/graph_cut_acquisition.json)

## Published Table 3 lists

On the published Table 3 lists the validation-selected challenger (incumbent + single-bond density + 0.25 x two-bond attention) ranked the correct molecule first for 11,576 of 17,556 spectra (65.94%), against 11,288 (64.30%) for the frozen baseline. Top-5 and top-20 counts were 15,246 and 16,308. The paired top-1 change had a molecule-cluster bootstrap 95% interval of +0.90 to +2.42 points (697 rescued, 409 lost). Molecule-macro top-1 moved from 61.32% to 64.85% (+2.87 to +4.22). Neither graph model met the development adoption gate, so the adopted pipeline is unchanged. [Exact evaluation](results/graph_cut_ring_exact.json)

**Label-free gate (negative).** A label-free gate that weights the single-bond channel by whether the top-ranked candidate's graph-cut path masses cover a strong measured peak, with weights chosen per peak-count tier on training folds, ranked the correct molecule first for 63.81% of 19,429 validation spectra, against 63.97% for the ungated single-bond weight and 61.80% for the incumbent alone. The paired change against the ungated weight was -0.16 points (molecule-cluster 95% interval -0.37 to +0.05; molecule-macro -0.31 points, interval -0.51 to -0.13). Against the incumbent the change was +2.01 points (interval +1.35 to +2.67). The gate did not meet its adoption rule, so it was not run on the Table 3 lists. [Validation record](results/graph_cut_gate_validation.json)

**Listwise stacker (negative).** A rank:ndcg model over the top-64 candidates of the single-bond reference score, using the incumbent, fragment, single-bond and two-bond channels and label-free peak coverage, ranked the correct molecule first for 62.23% of 19,429 validation spectra in molecule-grouped out-of-fold scoring, against 63.97% for the reference. Top-5 and top-20 were 85.24% and 92.61% against 84.17% and 91.74%. The change in top-1 was -1.74 points (molecule-cluster 95% interval -4.51 to +0.12; molecule-macro +0.47 points, interval -0.07 to +1.02). Recall of the true molecule within the top-64 list was 96.76%. The stacker did not meet its adoption rule and is not applied to the Table 3 lists. Caveat: the finalist9 delta used as a feature is out-of-fold on validation, whereas the paper delta is fit on all validation. [Validation record](results/graph_cut_stack_validation.json)

**Why the stacker lost top‑1, and a blended retry (negative).** The B2 loss was not a coding error. Only 0.02% of spectra had a tied top prediction. The loss came from fold 1 (−5.7 points, while folds 0 and 2 gained 0.14 and 0.38). One molecule with 548 validation spectra (PWAOOJDMFUQOKB) accounted for −251 of that fold's −371 net hits, because the stacker always replaced a reference order that was correct for that molecule. The model's largest splits were on the reference score itself (`S_minus_max_S`, `rank`). The retry, registered before its result was seen, blended instead of replacing: final = S + λ·prediction, with λ ∈ {0, 0.0625, …, 2} chosen by nested cross-validation inside each outer training split. The nested choices were λ = 0, 1 and 0 for the three outer folds. Out-of-fold top‑1 was 63.36% against 63.97% (−0.61 points, 95% interval −1.48 to +0.15; molecule-macro +0.09, interval −0.13 to +0.32), with 128 rescues and 247 losses. Top‑5 and top‑20 were 84.38% and 91.80% against 84.17% and 91.74%. On the pooled out-of-fold curve the best fixed λ was 0.0625, at 64.03% (+0.06 points). The blend did not meet its gate, so no Table 3 run was made. Given these features, a learned reranker adds little beyond the reference score. The `largest_molecule` field in this record was computed with an indexing error and is invalid. The code is fixed, and the per-molecule figures above come from a separate diagnostic. [Blend record](results/graph_cut_stack_blend_validation.json)

## Reproduction

The commands below start from the project’s existing MassSpecGym, MIST, finalist and fragment-model caches. The chemistry stages use RDKit. The learning and scoring stages use NumPy, PyTorch, SciPy and Numba. The tested Windows runtimes were native ARM64 Python 3.12 and the project’s portable RDKit interpreter. A single environment with all packages can run both sets of commands.

```powershell
$chem = "../../work/chem_python_x64/python.exe"
& $chem graph_cut_cache.py train panel val
python graph_cut_likelihood.py fit
python graph_cut_panel.py
python graph_cut_likelihood.py score-val
python graph_cut_likelihood.py validation
python graph_cut_evidence_audit.py
python graph_cut_retrieval.py neighbors
& $chem graph_cut_retrieval.py chemistry
python graph_cut_retrieval.py panel
python graph_cut_acquisition.py
python graph_cut_figure.py --chem-python $chem
& $chem graph_cut_ring_cache.py train panel val
python graph_cut_ring_attention.py fit
python graph_cut_ring_attention.py validate
& $chem graph_cut_cache.py paper
& $chem graph_cut_ring_cache.py paper
python graph_cut_ring_attention.py paper
```

The baseline score combines the existing finalist predictions with the frozen fragment detection and intensity channels. Their validation choices and exact published-list results are included in the repository. The existing Table 3 result for that baseline is 11,288 of 17,556 top‑1, or 64.30%. [Baseline exact evaluation](results/fragment_intensity_exact.json)

**Position caveat for the rejected B1 gate and B2 stacker.** In the cached lists the correct molecule is always column 0. `graph_cut_gate.py` picks the top candidate with `argmax`, and `graph_cut_stack.py` derives its `rank` feature from a stable sort. Both therefore break ties toward the answer in the roughly 1% of lists with a tie at the top. Neither was adopted, and neither should be reused without tie-neutral selection. See [SPECTRUM_CONTROLS.md](SPECTRUM_CONTROLS.md).
