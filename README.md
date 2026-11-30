# TwinCut: two-expert MS/MS structure retrieval

This repository holds the code, trained models and scripts for the paper in [paper/manuscript.pdf](paper/manuscript.pdf) (LaTeX source in `paper/latex/`). The model, TwinCut, ranks the candidate structures of a tandem mass spectrum when the molecular formula is known (the MassSpecGym formula-known retrieval task).

It combines two experts with 12 fitted weights:

- **Inverse expert:** the released MIST model (MassSpecGym + 4M augmentation). Its fingerprint posterior is compared with each candidate by two list-relative similarities, *balanced* and *whitened*.
- **Forward expert:** a 0.2M-parameter graph network that gives every single-bond and two-bond cleavage of a candidate its own rate. It mixes two charge carriers for [M+Na]+ and returns the log-likelihood of the observed fragment masses.
- **Cascade:** stage 1 ranks every candidate with the two MIST similarities and the single-bond likelihood (6 weights). Stage 2 re-ranks the top 32 with the two-bond likelihood (6 weights). Each stage has one weight vector per ion type.

| Hit@1 | MIST (cosine) | 40-weight ensemble | This model |
|---|---:|---:|---:|
| MassSpecGym validation, out of fold | 38.49% | 50.52% | **51.27%** |
| MassSpecGym test lists (scored once, pre-registered) | 40.23% | | **54.53%** |
| MassBank, external (2,536 spectra / 492 molecules) | 31.07% | 39.95% | **40.89%** |
| GNPS, external (5,162 spectra / 1,777 molecules) | 34.27% | 47.44% | **50.97%** |
| GNPS fresh set, pre-registered (5,074 / 1,771) | 34.18% | 46.55% | **49.96%** |

On the fresh set, the cascade beat the ensemble by 2.01 points per molecule (95% CI 0.87 to 3.17) and on [M+Na]+ spectra by 2.58 (CI 0.72 to 4.55), as pre-registered ([results/fresh_gnps.json](results/fresh_gnps.json)).

All tables are in [results/tables.md](results/tables.md). The controls are in [results/controls.json](results/controls.json), the size and list-length strata in [results/strata.json](results/strata.json), the test-fold score in [results/test_fold.json](results/test_fold.json), and the retrain check in [results/retrain_check.json](results/retrain_check.json). Pre-registrations are in `results/*_preregistration.json`.

## Layout

```
twoexpert/          package
  spectra.py        query format, peak preprocessing, observation tables
  data.py           MassSpecGym folds and external query sets as one view
  library.py        single- and two-bond fragment hypotheses (RDKit, numba)
  matching.py       peak-to-hypothesis mass-window matching (numba)
  ratetable.py      kind-level cleavage rate table (forward-model initialisation)
  model.py          forward model: GNN, likelihood, batched scoring
  panels.py, train.py   training panels and training loop
  mist.py           MIST featurisation, inference, balanced/whitened similarity
  fusion.py         per-list standardisation, listwise fit, cascade
  metrics.py, controls.py
scripts/            one script per pipeline step (below)
configs/            pipeline.json: every fixed constant in one place
models/             trained forward models, rate table, frozen fusion weights
reference/          external query identifiers, comparison outcomes, ablation results
results/            generated tables and controls
paper/              manuscript and figures
tests/              unit tests (no data needed)
```

## Setup

```
conda env create -f environment.yml
conda activate twoexpert
```

MIST featurisation and inference need the MIST package (github.com/coleygroup/MIST, commit 48e339b). Install it with `pip install -e` from a clone, or pass `--mist-src` to `scripts/score_mist.py`. A GPU is optional: training the forward models takes about 25 minutes per single-bond seed and an hour for the two-bond model on four CPU cores.

Large data lives in `data/`, which git ignores. Set `TWOEXPERT_DATA` to put it elsewhere. Downloads are described in [data/README.md](data/README.md).

## Regenerate the paper's tables and figures

If you have the score bundles (`data/scores/{val,massbank,gnps,gnps_fresh}.npz`, about 80 MB, written by the steps below), this takes a few minutes on a laptop:

```
python scripts/fit_fusion.py      # out-of-fold validation; refit compared with models/fusion.json
python scripts/evaluate.py        # results/tables.json, results/tables.md
python scripts/controls.py        # results/controls.json (needs data/mist/val_posterior.npy)
python scripts/stratify.py        # results/strata.json
python scripts/make_figures.py    # paper/figures/
```

## Full pipeline

```
python scripts/prepare_massspecgym.py                 # download MassSpecGym v1.5, build data/massspecgym
python scripts/build_libraries.py train               # fragment hypotheses of training molecules (RDKit)
python scripts/build_libraries.py train --two-bond
python scripts/fit_rate_table.py --out data/rate_table.npz   # optional: refit the shipped rate table
python scripts/train_forward.py bundle
python scripts/train_forward.py train --seed 1051     # also 1052, 1053; then --two-bond with seed 1051
                                                      # (add --out-dir to keep the released models)
# validation
python scripts/score_mist.py val --compact <msg_compact>/val/part_00000
python scripts/build_libraries.py val
python scripts/score_forward.py val
python scripts/shortlist.py val
python scripts/build_libraries.py val --two-bond
python scripts/score_forward.py val --two-bond
python scripts/score_forward.py val --two-bond --swap # spectrum-swap control
python scripts/fit_fusion.py
# each external set (query format in twoexpert/spectra.py)
python scripts/ingest_queries.py <queries.jsonl> massbank
python scripts/score_mist.py massbank --queries <queries.jsonl>
python scripts/build_libraries.py massbank
python scripts/score_forward.py massbank
python scripts/shortlist.py massbank
python scripts/build_libraries.py massbank --two-bond
python scripts/score_forward.py massbank --two-bond
python scripts/evaluate.py
```

`evaluate.py` scores every external query and reports on the primary set. For the GNPS sets, the primary set excludes molecules in MIST's augmentation set. That needs the `primary` and `mist4m_overlap` masks, which come from the `in_mist_augmentation_set` column of `reference/*_queries.tsv`. The comparison systems in the tables (the 40-weight ensemble and the MIST seven-transform head) are not rebuilt here. Their per-spectrum outcomes are in `reference/comparison_outcomes.npz`.

## Paper

`paper/latex/` holds the ACS achemso source (compile with `tectonic -X compile main.tex`, or pdflatex + bibtex) and `paper/manuscript.pdf` the compiled paper.

## Reproducibility notes

- Validation fusion fits are out of fold: three molecule-grouped folds, `numpy.random.default_rng(337)`.
- L-BFGS fits are not bitwise reproducible across runs or thread counts (score drift around 1e-5). A refit moves a few dozen shortlist cells at the rank-32 boundary and changes validation Hit@1 by less than 0.01 points. `fit_fusion.py` reports both. The frozen weights in `models/fusion.json` reproduce the published external scores to 1e-6.
- Run with the packaged models, the code reproduces the following outputs exactly: MIST similarity arrays, fragment hypotheses, two-bond tokens, the training match tables, and forward-model scores.

## Citation and licence

See the manuscript for references. `twoexpert/npsort.py` is MIT-licensed code from msms-models (see `LICENSES/`). Choose a licence for the rest before publishing the repository.
