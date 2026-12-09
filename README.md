# TwinCut: two-expert MS/MS structure retrieval

This repository holds the code, trained models and scripts for the paper in [paper/manuscript.pdf](paper/manuscript.pdf) (LaTeX source in `paper/latex/`). The model, TwinCut, ranks the candidate structures of a tandem mass spectrum when the molecular formula is known (the MassSpecGym formula-known retrieval task).

It combines two experts with 12 fitted weights:

- **Inverse expert:** the released MIST model (MassSpecGym + 4M augmentation). Its fingerprint posterior is compared with each candidate by two list-relative similarities, *balanced* and *whitened*.
- **Forward expert:** a 0.2M-parameter graph network that gives every single-bond and two-bond cleavage of a candidate its own rate. It mixes two charge carriers for [M+Na]+ and returns the log-likelihood of the observed fragment masses.
- **Cascade:** stage 1 ranks every candidate with the two MIST similarities and the single-bond likelihood (6 weights). Stage 2 re-ranks the top 32 with the two-bond likelihood (6 weights). Each stage has one weight vector per ion type.

| Hit@1 | MIST (cosine) | 40-weight ensemble | This model |
|---|---:|---:|---:|
| MassSpecGym validation, out of fold | 38.49% | 50.52% | **51.22%** |
| MassSpecGym test lists (pre-registered; later descriptive analyses in [PREREGISTRATIONS.md](results/PREREGISTRATIONS.md)) | 40.23% | | **54.53%** |
| MassBank, external (2,536 spectra / 492 molecules) | 31.07% | 39.95% | **40.89%** |
| GNPS, external (5,162 spectra / 1,777 molecules) | 34.27% | 47.44% | **50.97%** |
| GNPS fresh set, pre-registered (5,074 / 1,771) | 34.18% | 46.55% | **49.96%** |

On the fresh set, the cascade beat the ensemble by 2.01 points per molecule (95% CI 0.87 to 3.17) and on [M+Na]+ spectra by 2.58 (CI 0.72 to 4.55), as pre-registered ([results/fresh_gnps.json](results/fresh_gnps.json)).

All tables are in [results/tables.md](results/tables.md). The controls are in [results/controls.json](results/controls.json), the size and list-length strata in [results/strata.json](results/strata.json), the test-fold score in [results/test_fold.json](results/test_fold.json), and the retrain check in [results/retrain_check.json](results/retrain_check.json).

Further artifacts:

- **Pre-registrations.** [results/PREREGISTRATIONS.md](results/PREREGISTRATIONS.md) lists every pre-registration with the git commits that timestamp it and its result. The first two external looks ran in the development repository; verbatim copies are in `results/external_looks/`.
- **External candidate lists.** `reference/candidates/` holds the external candidate lists without spectra (SMILES in scored order, with PubChem CIDs for GNPS). `scripts/external_lists.py` exports them, digests a query file, and reassembles query files from public spectra. The digests are in [data/README.md](data/README.md).
- **Training seeds.** Four further two-bond training seeds are in `models/seeds/`, with results in [results/seed_robustness.json](results/seed_robustness.json) (`scripts/score_seed_variants.py`, then `scripts/seed_robustness.py`). These were run on a GPU cluster.
- **Independent baseline.** [reference/glacier_alone_massbank.json](reference/glacier_alone_massbank.json) is GLACIER alone over the MassBank lists (development repository, commit `82f6569`).
- **The 40-weight ensemble.** Its channels are implemented in [`development_snapshot/`](development_snapshot/), a verbatim snapshot of the earlier development repository. Only their per-spectrum outcomes are used in the paper.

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
models/             trained forward models, rate table, frozen fusion weights, extra two-bond seeds (seeds/)
reference/          external query identifiers and candidate lists, comparison outcomes, ablation results
results/            generated tables and controls
paper/              manuscript and figures
tests/              unit tests (no data needed)
development_snapshot/  archived code from the earlier development repository
```

## Setup

```
conda env create -f environment.yml
conda activate twoexpert
```

MIST featurisation and inference need the MIST package (github.com/coleygroup/MIST, commit 48e339b). Install it with `pip install -e` from a clone, or pass `--mist-src` to `scripts/score_mist.py`. A GPU is optional: training the forward models takes about 25 minutes per single-bond seed and an hour for the two-bond model on four CPU cores, and about two minutes for the two-bond model on one GPU slice. RDKit has no Windows ARM64 wheel. On such machines, use an x64 Python 3.12 environment (for example `pip install rdkit==2026.9.2 numpy==2.5.3 "scipy==1.16.*" "numba==0.68.*" "torch==2.14.*"`) for the steps that need RDKit: `ingest_queries.py`, `build_libraries.py`, `prepare_massspecgym.py` and MIST featurisation.

Large data lives in `data/`, which git ignores. Set `TWOEXPERT_DATA` to put it elsewhere. Downloads are described in [data/README.md](data/README.md).

## Regenerate the main tables and figures

Use the score bundles in `data/scores/` and the validation fold plan written by the steps below. For an older released validation bundle, first run `shortlist.py val --released-controls`, `build_libraries.py val --two-bond`, and `score_forward.py val --two-bond --reuse-released-validation-scores` to generate the additional fold-specific scores while retaining the fixed control shortlist.

```
python scripts/fit_fusion.py      # out-of-fold validation; refit compared with models/fusion.json
python scripts/evaluate.py        # results/tables.json, results/tables.md
python scripts/controls.py        # results/controls.json (needs data/mist/val_posterior.npy)
python scripts/stratify.py        # results/strata.json
python scripts/make_figures.py    # paper/figures/
```

## Score the validation and external sets

The trained forward checkpoints and fusion weights are included. Prepare MassSpecGym once. The training block is optional. For exact external results, use the three query files in `data/queries/` if available in your workspace, or obtain checksum-matched copies as described in [data/README.md](data/README.md). The paper's external table requires all three sets.

```
python scripts/prepare_massspecgym.py                 # download MassSpecGym v1.5, build data/massspecgym
# optional model retraining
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
# repeat this scoring block with massbank, gnps, and gnps_fresh
python scripts/ingest_queries.py data/queries/massbank.jsonl massbank
python scripts/score_mist.py massbank --queries data/queries/massbank.jsonl
python scripts/build_libraries.py massbank
python scripts/score_forward.py massbank
python scripts/shortlist.py massbank
python scripts/build_libraries.py massbank --two-bond
python scripts/score_forward.py massbank --two-bond
# run after all three external sets have been scored
python scripts/evaluate.py
```

`evaluate.py` scores every external query and reports on the primary set. For the GNPS sets, the primary set excludes molecules in MIST's augmentation set. The masks come from the `in_mist_augmentation_set` column of `reference/*_queries.tsv`. The comparison systems use stored per-spectrum outcomes in `reference/comparison_outcomes.npz`. The evaluator also reports score parity when a bundle includes `final_reference`.

## Paper

`paper/latex/` holds the ACS achemso source (compile with `tectonic -X compile main.tex`, or pdflatex + bibtex) and `paper/manuscript.pdf` the compiled paper.

## Reproducibility notes

- Validation uses three outer molecule-grouped folds (`numpy.random.default_rng(337)`). Each fold fits stage 1 and its scaling floors on the other two folds. That fitted stage 1 shortlists both the training and held-out rows. Stage 2 fits its weights and floors on the training shortlists that contain the target and ranks the held-out shortlists. Targets dropped by stage 1 count as misses.
- L-BFGS can move candidates near the rank-32 boundary across runs and thread counts. `fit_fusion.py` reports control-shortlist drift and the parameter difference from the released weights. With the frozen weights, the stored external scores reproduce to 1e-6.
- The paper's test and external results use the released frozen checkpoints and fusion weights. The fixed-shortlist validation controls use the released shortlist convention.

## Citation and licence

See the manuscript for references. `twoexpert/npsort.py` is MIT-licensed code from msms-models (see `LICENSES/`). Choose a licence for the rest before publishing the repository.
