# Ranking candidate molecules from a mass spectrum

Imagine two bottles contain molecules with the same numbers of carbon, hydrogen and oxygen atoms. The atoms can connect differently. A chemist measures pieces of the molecules with a tandem mass spectrometer. Given the formula, the spectrum and a list of possible structures, our program ranks the list. Hit@1 asks how often the recorded answer comes first. Hit@5 asks how often it appears among the first five.

## What the model learns

A molecular fingerprint is a list of yes/no answers about atom neighborhoods. The published MIST transformer reads peaks with their assigned elemental formulas, estimates which fingerprint bits the unknown structure has, and refines the estimate from a coarse fingerprint to a finer one. Its attention layers connect peaks that differ by chemically plausible elemental losses. We use the published model trained with additional simulated spectra. That model and its training data are contributions of the MIST authors. [Checkpoint and processed features](https://zenodo.org/records/23303289)

Our contribution in this round is the **candidate reranker**. It asks whether the candidate fingerprint agrees with the model's predictions, whether reference spectra support the candidate and whether candidate bond cuts can account for observed masses. It learns how to weight these clues using validation spectra. The benchmark score for augmented MIST that motivated this experiment is 40.31% Hit@1 under the formula-known protocol. [Published comparison, Table 3](https://arxiv.org/html/2606.19624v2)

| Clue | Calculation |
|---|---|
| Fingerprint alignment | Cosine similarity between the MIST output and candidate fingerprint. This is the local pretrained control. |
| Fingerprint likelihood | Sum the predicted log odds at each fingerprint bit present in the candidate. This scores each structure under an independent-bit model, up to a query-wide constant. |
| Candidate-set background | Subtract bit log odds estimated from the supplied candidates, using smoothing. This gives a different weight to evidence shared across the list. |
| Learned spectrum/structure similarity | The previously trained dual encoder embeds the measured spectrum and candidate fingerprint. |
| Structure-only control | A small neural network pools the candidate's active fingerprint bits and learns to distinguish training structures from formula-matched decoys. |
| Neighbor transfer | Similar training spectra vote on a likely fingerprint. Candidates are ranked by their agreement with that fingerprint. |
| Bond-cut evidence | Among the top 16 cosine candidates, including score ties at the cutoff, look for measured masses compatible with breaking one or two non-ring bonds. Other candidates receive zero bond-cut evidence. |

As a concrete chemistry example, cutting the carbon–carbon bond in ethanol leaves a CH3O component on one side if the original attached hydrogens are retained. Its neutral radical mass is about 31.0184 Da. Adding a proton mass gives about 32.0257, and adding a sodium ion mass gives about 54.0076. The scorer tests those masses plus a small fixed set of hydrogen shifts. This example illustrates the arithmetic. Actual ion formation, charge retention, rearrangement and fragmentation probability require additional chemistry. A peak near one of those masses can have several explanations.

The bond-cut code ignores precursor-adjacent peaks and padding. A one-cut mass match gets full credit, a two-cut match half credit. Peak contributions are weighted by the square root of relative intensity and normalized over eligible peaks. The mass tolerance is the larger of 0.003 Da and 15 ppm. Pure rings and disconnected salts receive zero evidence when no eligible cut is found. Validation of the arithmetic is recorded in [fragment checks](results/fragment_evidence_v2_checks.json).

## Validation and the two test protocols

The first phase already reported results on the public test fold. For this follow-up, the stack chooses its rule from validation outcomes. Three folds keep spectra from a given validation molecule together. Model fitting within these folds samples one spectrum per molecule plus an additional 2,000 spectra across the calibration pool. Candidate scores are standardized within each query. We compare each expert alone, constant expert weights, and weights that vary with candidate count. The winning family is chosen by out-of-fold top-one accuracy with random tie resolution and then fit on the entire calibration pool.

The per-molecule split applies to stack calibration. Some upstream experts were developed using aggregate validation performance. A new independent dataset would provide a stronger replication. On the public v1.5 candidate lists, the paired molecule bootstrap compares the frozen model with local cosine scoring. The published Table 3 comparison requires different candidate lists, target encodings and sorting. The final section describes how to reproduce that comparison on the exact paper lists.

## Reproduce from the delivered project folder on this PC

The folder layout is `outputs/plaksha_spectral_project` beside `../../work`. The bundled native Python handles tensor work and the isolated x64 RDKit Python handles chemical structures. The base dataset and Morgan fingerprint cache are prepared according to [first-round reproduction instructions](REPRODUCE.md). Follow that guide first in a new workspace. Its epoch-six dual checkpoint is included in `references/dual_epoch6.pt`, together with existing validation and test score files in `results`.

Use a fresh workspace with the same folder layout for a clean rerun. From the project directory, the following PowerShell commands identify the two interpreters and fetch the exact upstream code and external files. The workspace already contains the checked artifacts. The download commands support resuming interrupted transfers.

```powershell
$native = "$env:LOCALAPPDATA/Programs/Python/Python312-arm64/python.exe"
$workDir = (Resolve-Path ../../work).Path
$chem = Join-Path $workDir 'chem_python_x64/python.exe'
$mistDir = Join-Path $workDir 'mist_v2'
if (!(Test-Path $mistDir)) {
    git clone https://github.com/coleygroup/MIST.git $mistDir
    git -C $mistDir checkout 48e339be6535546c87ba4f6b81a0f787c2e4ac40
}
if ((git -C $mistDir rev-parse HEAD) -ne '48e339be6535546c87ba4f6b81a0f787c2e4ac40') { throw 'Unexpected MIST code revision' }
$manifest = (Get-Content (Join-Path $mistDir 'src/mist/artifacts.json') -Raw | ConvertFrom-Json).artifacts
foreach ($tag in 'msg-aug','msg-compact') {
    $item = $manifest.$tag
    $target = Join-Path $workDir $item.filename
    if (!(Test-Path $target) -or (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $item.sha256) {
        curl.exe --fail --location --retry 3 --continue-at - --output $target $item.url
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $tag" }
    }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $item.sha256) { throw "SHA256 mismatch for $tag" }
}
tar -xzf (Join-Path $workDir 'msg_compact.tar.gz') -C $workDir data/compact/msg/val data/compact/msg/test
```

| File | SHA256 |
|---|---|
| mist_msg_aug.ckpt | 9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177 |
| msg_compact.tar.gz | a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35 |

The MIST adapter reads formula vectors, ion types, peak intensities and types, peak counts and instruments from these files. Spectrum names join predictions to official rows. Candidate fingerprints come from the base cache. The inference loader takes no true molecular fingerprint as input. The published MIST features require prior peak formula assignment, so these commands describe the benchmark workflow for prepared spectra.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MIST_THREADS = '4'
& $native mist_rerank.py
& $native structure_prior_v2.py all
& $native structure_prior_audit.py
& $native nn_transfer.py val
& $native nn_transfer.py test
& $chem check_fragment_evidence_v2.py
& $chem fragment_evidence_v2.py
```

With all seven expert files present for each fold, fit the stack on validation and evaluate the frozen rule. Fitting once in a clean run writes `results/stack_v2_freeze.json`. For a delivered run that already has that file, use the evaluation command to replay it. [Neighbor method](NN_TRANSFER.md)

```powershell
& $native stack_v2.py fit
& $native stack_v2.py evaluate
```

The evaluation writes `MIST_V2_RESULTS.md` and `results/stack_v2_full_test.json`. Compare the measured top-one score with the local cosine baseline, the paired interval for the gain, and the named published score. These answer different questions about the reranker's contribution and the benchmark.


## Reproduce the published Table 3 task

The paper and the public v1.5 release refer to the same 17,556 acquisitions, with matching known formula, adduct and precursor mass to within 0.001 Da. The paper freezes a separate list of candidate **strings** for each acquisition. Only 4,110 lists match the v1.5 lists exactly in both content and order. Even after canonicalizing to 2D molecular identities, 8,372 lists differ. Use the paper targets, candidates, and sorting rule for the direct 40.31% comparison. Learned weights still come from the v1.5 validation set. Auxiliary encoders use their original v1.5 peak preprocessing. The released paper JSONL also supplies processed spectra with different peak filtering and intensity scaling. [Pool identity audit](results/table3_pool_identity_audit.json)

The authors' reference calculation thresholds each predicted fingerprint probability at 0.18791084736585617. It ranks by binary Tanimoto with the historical reversed NumPy 1.24 quicksort rule for ties. We run that procedure on their released probability vectors to reproduce the reference before comparing to our stack. These authors' vectors serve as a comparison input. The stack obtains its three MIST channels from our checkpoint inference. [Reference implementation](https://github.com/harrylaucngd/msms-models/tree/5f41fe9a47e64fd7eef3d7e7a3d755602320a462/paper/table3/mist_4m_aug)

The following commands use the same workspace and Python variables as above. The four files live in the authors' model repository on Hugging Face. The SHA256 checks cover the exact downloads used here.

```powershell
$paper = Join-Path $workDir 'paper_table3'
New-Item -ItemType Directory -Force $paper | Out-Null
$source = 'https://huggingface.co/harrylau/msms-models/resolve/a0ca4315c2cea14f819376181c21a164452251c5/data/paper'
$items = @(
    @('table3/queries.jsonl', 'a9a861398b764f3206fabb58f248ea0eb8a02e73c29dfce3a43452a925a416da'),
    @('table3/candidates_formula.jsonl', 'b83b94ad2cbe362500e7af4c9a2b5d964f7606d27268d5ebdef9073afd0d7fad'),
    @('posteriors/mist_4m_aug_table3/probabilities.npy', '18d2848a12861759f6d47c2b7f084361f7c31bd950cd9414980369ec451c0563'),
    @('posteriors/mist_4m_aug_table3/query_ids.npy', '74a3b3a5f134f36a70f6c005ac2f85896d899786966dbae68c7e5c444cafecaf')
)
foreach ($entry in $items) {
    $output = Join-Path $paper (Split-Path -Leaf $entry[0])
    if (!(Test-Path $output) -or (Get-FileHash $output).Hash -ne $entry[1]) {
        curl.exe --fail --location --retry 3 --continue-at - --output $output "$source/$($entry[0])"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $output" }
    }
    if ((Get-FileHash $output).Hash -ne $entry[1]) { throw "SHA256 mismatch for $output" }
}
& $chem paper_pool_features.py
& $native paper_mist_reference.py align
& $native paper_mist_reference.py paper test --pool exact
& $native paper_mist_cuts.py mist
& $native paper_control_scores.py
& $native paper_nn.py
& $chem paper_mist_cuts.py cuts
& $native paper_stack.py
```

The cache builder indexes every unique candidate string in the frozen test lists, reuses existing features for identical strings, and computes the missing fingerprints and identity keys with RDKit. The scoring scripts evaluate every candidate and keep paper order. The fragment channel only contributes on its MIST shortlist. The final evaluator checks that the published control rounds to 40.31% and compares each system on the same acquisitions. Its paired confidence interval resamples molecular identities. Inspect `TABLE3_RESULT.md` and `results/table3_stack_exact_full_test.json` for that comparison.
