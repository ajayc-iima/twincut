# Calibrating fingerprint evidence

The pretrained MIST model emits one probability for each of 4,096 molecular fingerprint bits. A bit represents a hashed atomic neighborhood. The probabilities can have different meanings across bits. Some neighborhoods are frequent, some are rare, and several neighboring bits can report similar structural evidence.

We use one spectrum from each of 4,000 distinct training structures. For each bit, a logistic calibration curve adjusts the scale and intercept of its original log odds. Regularization pulls uncertain estimates toward the original probabilities. A bit's weight also reflects how well it predicts its training targets relative to a constant-frequency predictor. The scorer discounts bits with many highly correlated fingerprint partners. These dependencies are estimated from the training structures alone.

Three candidate-scoring rules compete on an internal split of those 4,000 structures. Each rule is fitted on 3,200 molecules, and the remaining 800 choose the rule by top-one accuracy with uniform tie resolution. The alternatives are weighted cosine, weighted log odds relative to the candidate pool, and weighted log odds with the candidate frequencies shrunk toward training frequencies. The final curves use all 4,000 training structures. All three evaluation pools receive that same transform.

The upstream MIST model was itself trained with MassSpecGym training data and additional synthetic spectra. As a result, calibration performance on these training structures can be optimistic. The full validation comparison measures performance on different molecular identities.

From the project directory, with the native Python and workspace variables from [the second-round guide](ROUND2_METHOD.md), also extract the **training** compact feature arrays. Run the following commands after obtaining MIST validation and test predictions and preparing the exact paper candidate pool.

```powershell
tar -xzf (Join-Path $workDir 'msg_compact.tar.gz') -C $workDir data/compact/msg/train
& $native bitcal3_train_predictions.py
& $native bitcal3.py
```

The frozen rule is recorded in `results/bitcal3_freeze.json`, and its full validation comparison appears in `results/bitcal3_val_comparison.json`. The calibration coefficients and training probabilities are stored under `../../work/round3/bitcal3`. Candidate score arrays for the public validation split, public test split, and paper test observations are stored under `../../work/round3/{val,test,paper}/bitcal.npy`. Within each row, their column order follows the corresponding candidate list. Padding is negative infinity.
