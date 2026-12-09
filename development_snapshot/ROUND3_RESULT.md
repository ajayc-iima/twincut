# Third-round MassSpecGym results

On the exact published benchmark, the third-round model ranked the recorded structure first for **8,840 of 17,556 spectra (50.35%)**. The reproduced augmented MIST reference correctly ranked **7,076 (40.31%)**, and our previous model correctly ranked **7,470 (42.55%)**. [Published reference, Table 3](https://arxiv.org/html/2606.19624v2).

| Test pool | Hit@1 | Hit@5 | Hit@20 | Uniform-tie Hit@1 / @5 / @20 |
|---|---:|---:|---:|---|
| Exact published pool | 50.35% | 68.84% | 80.43% | 50.02% / 68.66% / 80.38% |
| Official v1.5 pool | 50.81% | 69.02% | 81.04% | 50.39% / 68.73% / 80.97% |

| Test pool | Reference | Reference Hit@1 | Third-round difference (paired 95% interval) |
|---|---|---:|---:|
| Exact published pool | Round 2 | 42.55% | +7.80 points (+5.81 to +9.90) |
| Exact published pool | Published augmented MIST | 40.31% | +10.05 points (+7.80 to +12.27) |
| Official v1.5 pool | Round 2 | 43.18% | +7.63 points (+5.54 to +9.81) |
| Official v1.5 pool | Published augmented MIST | 40.87% | +9.93 points (+7.82 to +11.99) |

Each reference and the new rule were scored on identical candidates within each comparison. The exact Table 3 evaluation uses descending reversal of NumPy 1.24 quicksort. The official v1.5 evaluation uses descending PyTorch argsort. The pool changes for 13,446 spectra.

Intervals resample molecules with replacement across 2,995 exact-paper identities, or 2,997 official-pool identities. Multiple spectra of the same molecule move together. Validation supplied the selection weights. The team had already seen earlier aggregate results from these public test spectra. The intervals condition on the selected models.

[Frozen selection](results/round3_freeze.json) · [Exact-paper predictions](results/round3_paper_full_test.json) · [Official v1.5 predictions](results/round3_test_full_test.json)
