# What a 90% top-one target would require

The frozen fourth-round model placed the correct structure first for **9,253 of 17,556 spectra (52.71%)** on the exact published formula-known candidate lists. A 90% score would require 15,801 first-place identifications, or **6,548 more**. With these rankings, the smallest shortlist that covers 90% of targets contains **52 candidates**. Even a perfect decision among a shorter list cannot recover structures excluded from it.

| Shortlist length | Correct structure present | Coverage | Correct structure absent |
|---:|---:|---:|---:|
| 1 | 9,253 | 52.71% | 8,303 |
| 5 | 12,235 | 69.69% | 5,321 |
| 12 | 13,611 | 77.53% | 3,945 |
| 20 | 14,293 | 81.41% | 3,263 |
| 50 | 15,776 | 89.86% | 1,780 |
| 100 | 16,622 | 94.68% | 934 |

Coverage uses the paper’s tie ordering and each spectrum’s entire candidate list. Once the shortlist length exceeds the number of supplied candidates, every target is included by construction. Coverage measures the upper limit for a perfect reranker restricted to that shortlist.

## How close are the wrong first choices?

For 8,297 mistaken rankings with at least one other incorrect candidate, the wrong first choice had mean Tanimoto similarity **0.333** to the target. The other incorrect candidates for those same spectra averaged **0.255**. The mean within-spectrum difference was **+0.078** (95% molecule-cluster bootstrap interval +0.044 to +0.109). Each query contributes equally. Similarity uses radius-2, 4,096-bit Morgan fingerprints without chirality. A higher similarity indicates shared local molecular environments. Confirming which arrangement produced the spectrum requires additional evidence.

| Candidate count | Spectra | Top-one errors | Comparable errors | Wrong winner similarity | Other decoy similarity | Winner percentile against other decoys |
|---|---:|---:|---:|---:|---:|---:|
| 1–16 | 1,761 | 560 | 554 | 0.360 | 0.286 | 56.7% |
| 17–64 | 2,907 | 1,149 | 1,149 | 0.385 | 0.333 | 60.2% |
| 65–255 | 6,813 | 3,690 | 3,690 | 0.359 | 0.265 | 62.3% |
| 256 | 6,075 | 2,904 | 2,904 | 0.275 | 0.205 | 65.3% |

The background excludes the winner and every correct candidate. The percentile gives half credit for a tie in fingerprint similarity. Repeated acquisitions of a molecule remain together in the bootstrap. These are descriptive diagnostics for a model evaluated previously on the same public data.

[Full numerical audit](results/round6_round4_error_audit.json) · [Fourth-round model](ROUND4_RESULT.md)
