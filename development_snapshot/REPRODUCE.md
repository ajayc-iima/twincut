# Reproduce the implementation

The data revision is `018a9542378725cf5620423f930608730c36dd8c` of `roman-bushuiev/MassSpecGym`. Input SHA256 values are in `results/data_provenance.json`. Upstream code was inspected at `f259fe3780d5bd227fc6ece36ce6f397c2eef716`; the training model here is an independent implementation.

## Data and environments

The local workspace uses native ARM64 Python/PyTorch for CPU work, an isolated x64 RDKit runtime for chemical features, and a separate x64 PyTorch/DirectML runtime for the Adreno GPU. `results/software_provenance.json` records actual versions. `requirements_directml.txt` is separate because DirectML requires an older compatible PyTorch build. Do not install it into the native training environment.

By default, data lives in `../../work/massspecgym_data` relative to this project directory. For another machine, set the environment variable `MASSSPECGYM_DATA_DIR` to an absolute directory. The downloader, feature builders, trainer and paired bootstrap use that directory. Allow at least 8 GB for inputs, caches and run outputs, excluding Python environments.

From the project directory, in appropriate Python environments:

```text
python download_data.py
python prepare_data.py --workers 4
python prepare_metadata.py
python test_model.py
python test_pipeline.py
```

The first download uses the pinned revision, not the latest repository state. Completed input files are SHA256-verified. Feature generation includes all supplied candidates and preserves the official folds. Its resumable fingerprint stage is useful on a laptop.

## Exact run settings

Each completed run's `config.json`, `history.jsonl`, `best.pt` and `latest.pt` record its settings and outcome. Later runs also archive source code at launch in `source.zip`. The explicit campaign files in `results/` preserve complete command argument lists; they contain this PC's paths, so update paths when moving them to another computer.

The basic from-scratch ranking control was launched with:

```text
python experiment.py train --name reproduce_dual_s17 --model dual --metadata --width 128 --dropout 0.1 --seed 17 --lr 0.0003 --weight-decay 0.01 --batch-size 32 --train-candidates 64 --epochs 6 --eval-batch 16 --device cpu --threads 4
```

The actual run was first completed at three epochs and then resumed to six. A frozen epoch-three snapshot, rather than a moving checkpoint, is the prior for the second attention comparison. Both refiners copy its candidate encoder and keep its full prior frozen:

```text
python experiment.py train --name reproduce_s1_s17 --model recursive_prior --prior-checkpoint references/dual_epoch3.pt --prior-temperature 8 --mass-frequencies 64 --mass-frequency-max 100000 --width 128 --peak-layers 2 --rounds 1 --seed 17 --lr 0.0001 --batch-size 32 --train-candidates 64 --epochs 1 --max-steps 1500 --device dml --threads 2 --eval-batch 32
```

Change only the run name and `--rounds 4` for the paired recurrent model. `--device dml` requires the isolated DirectML interpreter; use `--device cuda` on an allocated NVIDIA GPU. Different hardware is not an interchangeable compute budget.

The supplementary two-objective ranking model adds `--aux-fp-weight 1`. Its matched hard-negative variant additionally uses `--hard-negatives 4`; all extra negative molecules are from labelled training structures with the same formula. Exact capped run commands are in `results/multitask_campaign.json`. These are separately documented exploratory experiments.

## Validation and held-out evaluation

```text
python experiment.py evaluate --checkpoint runs/RUN_NAME/best.pt --fold val --output results/RUN_NAME_full_val.json --batch-size 32 --device cpu --threads 2
```

All candidates are retained. Reports include per-spectrum metrics, expected random-tie scores, score arrays and checkpoint hashes. Add `--shuffle-spectra` for the diagnostic that retains query formula/context and swaps spectral inputs within mass/adduct groups.

After selecting models using full validation, `freeze_selection.py` requires matching checkpoint hashes in the validation reports. Its immutable output is required by test evaluation. `ensemble_scores.py` has a separate validation fitting mode and checks frozen component/configuration hashes before test fusion. No test fitting mode exists.

`compare_results.py` computes a paired molecule-cluster bootstrap. Its uncertainty interval is conditional on supplied checkpoints; it does not replace repeated training seeds.

## Optional cluster execution

`train.sbatch` and `smoke_test.sbatch` are prepared launchers, not submitted jobs. Set `MASSSPECGYM_DATA_DIR`, use the cluster's supported Python/PyTorch module, and provide the same model arguments as the local command. The trainer supports CUDA and includes an internal time cap. Avoid requesting a training cap that extends beyond the scheduler's two-hour allocation; allow time for final validation and checkpoint writing.

The full original three-seed cluster campaign has not been executed locally. Distinguish the original proposal, actual local pilots, and any later cluster reproduction when presenting results.

## Rank a supplied spectrum

`demo/input.json` illustrates the input schema: measured `mzs` and `intensities`, known `formula`, `precursor_mz`, neutral `parent_mass`, `adduct`, optional acquisition metadata, and `candidate_smiles`. It contains no correct-candidate label. The current feature adapter supports the benchmark's proton and sodium adducts and 1–256 formula-matched candidates.

```text
<chemistry-python> prepare_inference.py --input demo/input.json --output demo/features.npz
<training-python> predict.py --checkpoint references/dual_epoch6.pt --features demo/features.npz --output demo/prediction.json
```

The feature adapter matches benchmark preprocessing, verified against a cached validation example. The predictor returns the ranked candidates and raw scores; these scores are not probabilities of chemical correctness. The included demo is an explicitly selected validation illustration, not a new accuracy measurement. Its provenance and feature/score parity check are saved.
