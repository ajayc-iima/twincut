# Neighbour fingerprint transfer

Run the native NumPy 2 / SciPy / PyTorch environment from this directory:

```powershell
python nn_transfer.py val
python nn_transfer.py test
```

The first command builds a spectral library using the official training fold and selects the formula coefficient and softmax temperature on the full validation fold. The second reads that selection and verifies the exact source hash before applying it. The source and selection are shared between folds. All candidate structures participate in each evaluation.

Each training prototype averages normalized spectra for one training structure and adduct. Fragment and precursor-minus-fragment masses each have a separate channel. Each mass allocates square-root-intensity weight to its two nearest 0.04 Da bins, and corpus frequencies give rare spectral features more weight. The precursor token and peaks within 1.5 Da below or above the precursor are excluded from fragment features, as are all peaks heavier than the precursor. Queries are compared to all prototypes using spectral cosine similarity and the Bray–Curtis distance between formula element counts. Heteroatoms count twice. The 32 best prototypes contribute their structure fingerprints using softmax weights.

The final score is 40 times the continuous Tanimoto similarity between the predicted fingerprint and each supplied candidate fingerprint. The scalar uses dot products and squared norms, and the factor 40 sets a convenient scale for ensemble calibration. Query structures, candidate positions, and query identifiers are excluded from scoring. Identifiers index feature storage and group repeated candidate lists for efficient calculation.

The published reference uses fragment subformula assignments and individual library spectra. The implementation here uses experimental peak and neutral-loss masses and pooled training prototypes. Its validation metric is mean top-one hit probability under uniform tie resolution. The benchmark comparison also reports standard Hit@1, Hit@5, and Hit@20. [Reference implementation details, Appendix A.3](https://arxiv.org/html/2606.19624v2)
