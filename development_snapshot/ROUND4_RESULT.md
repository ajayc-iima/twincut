# Re-evaluating the Gemini changes on the published candidate pool

All methods ranked the same 17,556 spectra against the exact Table 3 candidate lists, using the paper's reverse NumPy 1.24 sorting convention. The previous neural model and its training source matched their frozen SHA-256 hashes.

| Method | Hit@1 | Hit@5 | Hit@20 |
|---|---:|---:|---:|
| Reproduced augmented MIST | 40.31% | 58.87% | 73.02% |
| Frozen round-three neural ranker | 50.35% | 68.84% | 80.43% |
| Spectral comparison | 50.89% | 69.04% | 81.58% |
| Candidate typicality | 52.42% | 68.45% | 80.26% |
| Both corrections (exploratory) | 52.71% | 69.69% | 81.41% |

## Where the improvement came from

Gemini's diagnostic computes how typical a structure is among the supplied candidates from their Morgan fingerprints alone. On the distributed v1.5 test lists this scored 21.27% top-one under uniform tie resolution. The prior measures the composition of the retrieval database; it needs no measured spectrum. We fitted its additive coefficient on out-of-fold validation scores, separately for lists below 256 and lists of exactly 256.

The spectral comparison takes the previous model's leading 12 candidates, including ties. For each competing pair it compares predicted fingerprint probabilities on bits present in only one member. It averages these pairwise differences over the distinct shortlisted fingerprints, rewarding a candidate when the measured spectrum supports its distinguishing substructures. Validation selected the correction weight before the exact-paper evaluation.

The spectral correction added 95 top-one identifications on the exact lists. The paired 95% molecule-bootstrap interval for its gain was +0.27 to +0.85 points. Replacing only this correction's fingerprint prediction with another acquisition's prediction from the same broad precursor-mass/adduct group yielded 50.51% top-one. The underlying neural scores stayed fixed. Donors can include replicate spectra of the same molecule.

The combined result added 413 top-one hits versus round three. Its paired 95% interval was +1.19 to +3.55 points. We tested the combination after seeing the individual test results. Both coefficients remained fixed. This exploratory follow-up and the previous rounds reused the public test set. The intervals describe variation across molecules for these fixed systems.

A second v1.5 check reran Gemini's candidate-assignment control in small batches. The round-three model scored 50.39% under uniform ties, 37.44% when both whitening inputs were zeroed, and 3.26% when all channels except the learned structural prior were jointly reassigned among candidates. The last intervention breaks score-to-candidate correspondence, including candidate-dependent components of those channels. It does not isolate the causal effect of removing the measured spectrum.

## Reproduce

Use the checked project data and checkpoints described in [the method guide](ROUND2_METHOD.md). From the project directory, run the following with the native Python environment. The Gemini script prepares the two candidate-norm caches used for fitting the typicality correction.

~~~powershell
python eval_run_b.py
python gemini_streamed_controls.py
python duel4.py
python gemini_prior4.py
python compose4.py
python -c "import duel4,json; duel4.run('paper',json.loads((duel4.R/'duel4_freeze.json').read_text())['chosen'],swap=True)"
python report_round4.py
~~~

## Adduct-specific follow-up

I ran the externally added sodium-gating scripts. Setting the typicality weight to zero for [M+Na]+ improved uniform-tie validation Hit@1 from 47.908% to 48.304%. The exact paper test reversed that gain, falling from 52.332% to 51.914% under the same uniform-tie metric. Within sodium spectra, the score fell from 34.82% to 32.72%. The combined model without the sodium gate remains the best measured version. The contested-candidate fragment boost improved validation by at most 0.036 percentage points and was left as a validation experiment.

Reproduce with python round5_val_experiments.py and python eval_test_na_gating.py from this directory. The sodium test script groups its interval by distributed SMILES strings. The primary comparison above groups by paper molecular identities.
