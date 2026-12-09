# Exact Table 3 replication

The frozen scoring rule ranked the recorded structure first for **7,470 of 17,556 spectra (42.55%)**. The released reference predictions gave **7,076 correct (40.31%)** on the same spectra, targets, candidate structures and sorting convention. Both used the authors’ released formula-known test pool. [MassSpecGym in the Wild, Table 3](https://arxiv.org/html/2606.19624v2).

The paired difference was **+2.24 percentage points**. A 5,000-resample bootstrap clustered by 2,995 molecules gave a 95% interval of **-0.07 to +4.49 points**. Hit@5 was 63.49%, Hit@20 was 76.90%, and expected Hit@1 with uniform tie resolution was 42.32%.

| Comparison model on the exact paper candidates | Hit@1 | Full-model gain (paired 95% interval) |
|---|---:|---:|
| published augmented mist | 40.31% | +2.24 points (-0.07 to +4.49) |
| mist cosine | 40.49% | +2.06 points (-0.21 to +4.34) |
| mist only | 40.61% | +1.94 points (-0.08 to +3.93) |
| without fragment | 39.67% | +2.88 points (+0.84 to +4.89) |

The full rule and each ablation were selected on the official v1.5 validation fold. We applied those frozen choices to the paper candidates. The prior project had already reported test results on the official release. These intervals measure variation across molecules for fixed models and exclude uncertainty across retraining seeds.

[Frozen choices](results/stack_v2_freeze.json) · [Per-spectrum predictions](results/table3_stack_exact_full_test.json) · [Official v1.5 results](MIST_V2_RESULTS.md)
