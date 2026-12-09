# Project state and working rules

Read this first. It records where the project stands, the rules every experiment follows, and what has already been tried, so new sessions (Claude, Codex, or a person) do not repeat work. Update the relevant section whenever you finish an experiment. Last updated 2026-11-25.

## Task
MassSpecGym v1.5 formula-known retrieval: rank the supplied same-formula candidate structures for each MS/MS spectrum. Development uses 19,429 validation spectra. The reported number uses the exact published Table 3 candidate lists (17,556 test spectra, the "paper" split).

## Scoreboard (Table 3 top-1)

| System | Top-1 | Status | Record |
|---|---:|---|---|
| Published augmented MIST (reproduced) | 7,076 (40.31%) | reference | [TABLE3_RESULT.md](TABLE3_RESULT.md) |
| Round 8 combined model | 10,840 (61.75%) | previous headline | [ROUND8_RESULT.md](ROUND8_RESULT.md) |
| finalist9 + fragment detection/intensity channels | 11,288 (64.30%) | current frozen incumbent, README headline | [results/fragment_intensity_exact.json](results/fragment_intensity_exact.json) |
| incumbent + single-bond graph density + 0.25 × two-bond ring attention | 11,576 (65.94%), paired 95% CI +0.90 to +2.42 pts | challenger, **not adopted** (failed the validation gate) | [results/graph_cut_ring_exact.json](results/graph_cut_ring_exact.json) |

| incumbent + set9 candidate-library prior (w = 1.5), **spectrum-free** | 11,787 (67.14%), paired 95% CI +1.21 to +4.62 pts | passed its pre-registered gate; **reported separately, not the headline** | [SET9_LIBRARY_PRIOR.md](SET9_LIBRARY_PRIOR.md) |

The README headline moved from 61.75% to the 64.30% incumbent on 2026-11-25, at the project owner's request. Spectrum-free components such as set9 never enter the headline (see "Literature context").

## Literature context (from a 2026-11-25 review; verify citations before use)
- The MassSpecGym authors' v1.5 audit ("MassSpecGym in the Wild", reported as arXiv:2606.19624) lists MIST 4M-aug at 40.31% as the best published formula-known result. It reports that **PubChem default candidate order alone scores 49.98%** with no spectrum, and that v1.5 left this candidate-ranking bias unresolved. A large jump over 40.31% will be read as a possible shortcut.
- Consequences for this project: (1) every library or structure prior must be reported separately from the spectral headline; (2) a spectrum-masked control; (3) results by Tanimoto similarity to training molecules (the audit excludes ≥ 0.7); (4) no channel may use supplied candidate position.
- **Done on 2026-11-25 ([SPECTRUM_CONTROLS.md](SPECTRUM_CONTROLS.md)).** The spectrum-free system (all priors, fitted on validation) scores 37.55% on Table 3, so the spectrum adds +26.75 pts (CI +22.94 to +30.69). Excluding similarity ≥ 0.7, the incumbent scores 62.42%. Graph-cut evidence gains most on dissimilar molecules (+2.87 below 0.40). **The cached answer is always column 0.** Adopted components were verified tie-neutral and permutation-equivariant. Never break ties with `argmax` or a stable sort over candidate columns; the rejected B1 and B2 code did.
- Fragment enumeration is not new on its own (MetFrag, MAGMa, CFM-ID, FraGNNet, ICEBERG, GLACIER). The novel parts here are listwise training against same-formula rivals and the measurement-dependence controls (isomer panels, spectrum swap). A reported competitor, Xue et al. (arXiv:2611.28096), audits two-stage reranking with a spectrum swap and finds no learned structural discrimination. Our swap result (69.60% → 22.21%) is the contrast.
- A corrected abstract and publication assessment came from that review. The abstract's validation (+2.17), isomer-panel (+5.31) and swap figures all belong to the **single-bond** model. The two-bond model added nothing measurable. The isomer-panel baseline is MIST cosine.

## Rules every experiment follows
1. Choose every weight, threshold, feature and hyperparameter on validation only, using the three molecule-grouped folds `np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)`.
2. Freeze the choice, then run the `paper` (Table 3) stage **once**. Never tune on it and never rerun it. The public test has already been used during development, so every reuse weakens the result.
3. Adoption gate: a gain of at least +3 pts top-1 on validation, a paired molecule-cluster bootstrap lower endpoint above zero, and an improvement on the fixed measured-isomer panels. Pre-registered experiments may set a smaller gate, which must be recorded in their validation JSON before any paper run.
4. Report negative results in the experiment's markdown file and commit them.
5. Never edit an existing `results/*.json`. Write new files instead.
6. Large caches live outside the repo in `../../work/` (git-ignored types: npy, npz, ckpt). Do not delete them.

## Environment pitfalls
- Windows ARM64 (Snapdragon). Any script using numba must run `os.environ.setdefault("NUMBA_CPU_NAME", "generic")` **before** importing numba, either directly or through a module that imports it. Host-CPU code generation aborts with an LLVM error, "DefIdx 1 exceeds machine model writes … TargetSchedule.cpp:226".
- RDKit stages run with `../../work/chem_python_x64/python.exe`. Learning and scoring stages use plain `python` (NumPy, PyTorch, SciPy, Numba, xgboost 3.4.1; LightGBM is not installed).
- Helpers: `load, normalized, tied, official, digest` are in `round8_evaluate.py`. `Library, measurements, lower, incumbent, interval, GRID` are in `graph_cut_likelihood.py`.

## Already tried (do not repeat without a new idea)

| Idea | Validation result | Record |
|---|---|---|
| Single-bond graph-cut fragment density | 61.80 → 63.97% (+2.17, CI +1.44 to +2.93). Not adopted: short of the 3-pt gate | GRAPH_CUT_EXPERIMENT.md |
| Two-bond / ring-opening attention on top of that | +0.06 pts. Not adopted | results/graph_cut_ring_validation.json |
| Label-free gate (peak-count tier × whether the top candidate explains a strong peak) | −0.16 pts (CI −0.37 to +0.05). Negative | results/graph_cut_gate_validation.json |
| xgboost rank:ndcg stacker over the top 64 candidates (replaces the reference order) | top-1 −1.74 (CI −4.51 to +0.12). Not a bug: one molecule with 548 spectra gave −251 net hits in fold 1 | results/graph_cut_stack_validation.json |
| Same stacker blended, S + λ·pred, λ chosen by nested CV | −0.61 (CI −1.48 to +0.15); best pooled λ is +0.06. A learned reranker adds little beyond S with these features | results/graph_cut_stack_blend_validation.json |
| Analogue-spectrum retrieval transfer | −0.02 pts on the isomer panels. Null | results/graph_cut_retrieval_panel.json |
| Model-selected second collision energy | No gain over random. Only 76 molecules qualified | results/graph_cut_acquisition.json |

## Known facts that should shape new ideas
- Graph evidence hurts only where the *correct* molecule's fragments explain no strong peak (6,709 validation spectra: 47.16 → 43.41%). That condition can't be observed without the label. Whether the top-ranked candidate explains a strong peak is not a usable proxy (the B1 gate gave every cell a positive weight).
- Headroom: on validation, top-1 is 63.97% but top-5 is 84.17%. On Table 3, the target is in the top-16 shortlist for 15,436 spectra.
- On the measured-isomer panels (509 molecules), graph evidence lifts molecule-balanced top-1 from 65.84% to 71.15%. Swapping in an isomer's spectrum drops graph-only accuracy from 69.60% to 22.21%, so the model responds to the measured ions.

## Parked work (branch `parked/round9`, not on main)
- `set9.py`: rebased and evaluated on 2026-11-25, now on main (see SET9_LIBRARY_PRIOR.md). The parked copy is the original version.
- `reverse9.py` (spectrum prediction from analogues) and `evidence9.py` (ion/structure late interaction): never run. Both target Round 8.
- `graph_cut_joint.py` (author unknown, appeared 2026-11-25 12:03): joint weighting of the two graph channels. **It scores the paper split in the same run as validation, so it would reuse the test set.** Restructure it to freeze on validation first.
- Recover any of these with `git checkout parked/round9 -- <file>`.

## Removed from main on 2026-11-25
Commit `c4c7b36` removed 13 one-off diagnostic scripts with no cited output (audit_adduct_and_regression, audit_spectrum_free_256, bootstrap_na_fix, check_null_correlation, check_tiebreak, check_val_ensemble, explore_duel_k, explore_ensemble, fast_explore_duel_k, fast_frag_duel, frag_boosted_duel, val_weight_k24, inspect_weights). It also stopped tracking the run-queue `results/*.status.json` files, which are now git-ignored. Recover a file with `git show c4c7b36^:<file>`.
