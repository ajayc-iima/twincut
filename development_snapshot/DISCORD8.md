# Fingerprint evidence on disputed candidates

The model compares the ten highest-scoring candidates from round four. For every pair it counts the molecular fingerprint bits found in just one rival. A small neural network sees the spectrum encoder's confidence distribution on those bits, the frequency of the bits across training molecules, the overlap between the rivals, and three query properties (peak count, candidate count and adduct). Its outputs reverse sign when the rivals exchange places. An average weighted by the incumbent scores determines each candidate's correction. The correction is bounded to three logit units. If a tie across the shortlist boundary would exceed ten slots, the whole tied group receives zero correction. Every candidate outside the shortlist also receives zero correction.

## Validation

We trained with three folds grouped by the distributed molecular key and evaluated all 19,429 validation spectra. Each fold held out all acquisitions from its assigned validation molecules. The network used cross entropy on the whole list through an aggregated outside-shortlist probability and trained for ten epochs. We sampled up to four acquisitions per molecule each epoch. MIST probabilities came from the upstream checkpoint. The marginal bit frequencies and reliability weights came from the previously fitted 4,000-molecule training calibration.

| Multiplier of neural correction | Validation top-one, uniform ties |
|---:|---:|
| 0 | 47.9084% |
| 0.25 | 48.4094% |
| 0.50 | 48.7721% |
| 1.00 | 49.2929% |

The full-strength correction improved each fold. The three fold gains were 1.81, 0.88 and 1.47 percentage points. The paired molecule-bootstrap interval across validation predictions was +0.59 to +2.09 percentage points (3,000 draws over 3,184 molecular keys). The multiplier was selected on these out-of-fold predictions. The model was then fitted to all validation groups with the same settings. Reported validation uncertainty describes these fixed out-of-fold comparisons and excludes uncertainty from model selection. Earlier rounds examined the official paper test set.

## Reproduce

Run from the project directory with the native Python environment and the caches used by round four, including MIST probabilities, fingerprints, candidate pools, bit calibration and round-four logits.

~~~powershell
python discord8.py val
python discord8.py train
python discord8.py paper
~~~

The first command builds the validation pair features. The second fits the folds, freezes the multiplier and refits the model. The third creates a correction matrix in official Table 3 candidate order. The paper scoring path reads query identifiers, counts, spectra, candidate fingerprints, model weights and existing scores. The identification labels are used only by the separate evaluator.

To reproduce inference with the saved checkpoint, create the workspace directory and copy the two versioned files before running the paper command.

~~~powershell
New-Item -ItemType Directory -Force ../../work/discord8 | Out-Null
Copy-Item references/discord8/model.pt ../../work/discord8/model.pt
Copy-Item results/discord8_freeze.json ../../work/discord8/freeze.json
python discord8.py paper
~~~

Add the frozen multiplier times the relevant correction matrix to the aligned round-four scores. The matrices live under `../../work/discord8/` and are named `val_oof_delta.npy` and `paper_delta.npy`. The full refit model has SHA-256 `140f3f790b080aa7ba11178da142d6076b5fbd01b6bea5ffd84cf3ef0615d124`. The out-of-fold validation correction matrix has SHA-256 `923cd43df4f353789ba2108ebf533d124118eb196dd98e784877f333a6569d9b`.

## Separate forward-response experiment

A train-only ridge model predicted expected spectrum-encoder responses from 4,000 true molecular fingerprints. It retained the direct bit and up to 16 outgoing cross-bit weights per input bit. We used the inferred responses to score up to 32 shortlisted candidates via a regularized inverse, distance and cosine similarity. Validation selected zero weight for this correction. Its matrix was excluded from the neural tournament. The fixed experiment can be reproduced with `python likelihood8.py fit`, `python likelihood8.py val` and `python likelihood8.py select`. Its validation results are recorded in `results/likelihood8_freeze.json`.
