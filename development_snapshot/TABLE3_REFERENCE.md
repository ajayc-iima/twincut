# Reproducing the published Table 3 comparator

The authors report 40.31% top-one retrieval for MIST 4M-aug on 17,556 test spectra. Their configuration thresholds the continuous 4,096 fingerprint probabilities at 0.18791084736585617 and sorts the binary Tanimoto scores by reversing NumPy 1.24's ascending quicksort. Both choices matter when equal scores occur. [Published configuration](https://github.com/harrylaucngd/msms-models/blob/5f41fe9a47e64fd7eef3d7e7a3d755602320a462/paper/table3/mist_4m_aug/config.yaml) · [Reference sorting code](https://github.com/harrylaucngd/msms-models/blob/5f41fe9a47e64fd7eef3d7e7a3d755602320a462/src/msms_models/models/retrieval/fingerprint.py)

The published inputs contain the same 17,556 spectrum IDs as the ordinary v1.5 test release. However, 8,372 lists differ in their multiset of 2D structure identities and 717 target identities differ. The following procedure uses the frozen paper queries, targets and candidates directly. Molecules with a previously cached identical SMILES reuse its packed fingerprint. RDKit computes the remaining 42,812 unique SMILES in the released forward candidate pool.

From the workspace root in PowerShell, download the four objects using their pinned revision:

```powershell
$dir='work/paper_table3'
New-Item -ItemType Directory -Force $dir | Out-Null
$base='https://huggingface.co/harrylau/msms-models/resolve/a0ca4315c2cea14f819376181c21a164452251c5/data/paper'
foreach ($item in @('table3/candidates_formula.jsonl','table3/queries.jsonl','posteriors/mist_4m_aug_table3/query_ids.npy','posteriors/mist_4m_aug_table3/probabilities.npy')) {
    $name=Split-Path -Leaf $item
    curl.exe -sSfL --retry 3 "$base/$item" -o "$dir/$name"
    if ($LASTEXITCODE) { throw "Download failed for $name" }
}
$project='outputs/plaksha_spectral_project'
& work/chem_python_x64/python.exe "$project/paper_pool_features.py"
& python "$project/paper_mist_reference.py" paper test --pool exact
```

Here, python denotes the native project runtime with NumPy 2 and PyTorch. The paper_mist_reference.py program joins the posterior rows by spectrum identifier, compares each predicted binary fingerprint to every candidate by intersection divided by union, and evaluates InChIKey14 identity. Its published-reference result was 40.3053% Hit@1, 58.8745% Hit@5, and 73.0235% Hit@20. Sorting the same scores with the locally installed CPU TorchMetrics convention gives 40.8237% top-one. Uniform random resolution of exact ties gives 39.2465%.

To compare the locally recomputed encoder probabilities, change the action from paper to local. To compare on the ordinary v1.5 candidate lists, change the pool from exact to official. To reproduce the nearest-neighbour expert on the exact paper pool, run paper_nn.py after freezing nn_transfer.py on validation.

[Published evaluation rows](results/table3_released_exact_full_test.json) · [Candidate identity audit](results/table3_pool_identity_audit.json) · [Paper asset snapshot](https://huggingface.co/harrylau/msms-models/tree/a0ca4315c2cea14f819376181c21a164452251c5/data/paper)
