# MassSpecGym formula-known structure retrieval

On all 17,556 official v1.5 test spectra, the selected model ranked the recorded structure first in **43.18%** of cases and among the first five in **63.55%**. The published Table 3 reproduction package uses different candidate structures for 13,446 spectra and its own tie convention. Applying the same frozen scoring rule to those exact paper candidates gave **42.55%**, against the reproduced **40.31%**. [Exact Table 3 comparison](TABLE3_RESULT.md).

| Measure | Result |
|---|---:|
| Hit@1 with uniform tie resolution | 42.66% |
| Hit@20 | 77.20% |
| 95% molecule-bootstrap interval for Hit@1 | 39.98% to 46.36% |
| Locally evaluated pretrained MIST with cosine scoring | 40.95% |
| Gain over that local control (paired 95% interval) | +2.22 points (+0.17 to +4.29) |

| Prespecified ablation | Test Hit@1 | Full model gain (paired 95% interval) |
|---|---:|---:|
| mist_only | 40.99% | +2.19 points (+0.31 to +4.03) |
| without_fragment | 40.14% | +3.04 points (+1.18 to +4.96) |

## How the model was chosen

The selected family was `count_conditional`. A three-fold comparison kept spectra from each validation molecule together and scored every validation spectrum out of fold. The scalar stack uses a linear combination of expert scores standardized within each candidate list. The conditional version also learns how weights vary with list length. After choosing the family, we refit its parameters on the validation calibration sample and froze them before test scoring.

| Family | Out-of-fold expected Hit@1 |
|---|---:|
| expert:mist_v2_cosine | 38.49% |
| expert:mist_v2_likelihood | 35.90% |
| expert:mist_v2_balanced | 39.65% |
| expert:dual_epoch6 | 13.42% |
| expert:structure_prior_v2 | 7.14% |
| expert:nn_transfer | 14.34% |
| expert:fragment_evidence_v2 | 23.96% |
| global | 41.50% |
| count_conditional | 41.59% |

The pretrained MIST checkpoint benefits from external synthetic spectra. Its contribution is measured by running the unmodified cosine scoring control on the same candidates. [Pretrained checkpoint release](https://zenodo.org/records/23303289).

An earlier experiment had already opened this public test fold. This follow-up selected its new scoring weights on validation. A fresh external dataset would provide a fully independent replication. Bootstrap intervals cover variation across test molecules for these fixed models.

The frozen weights and score hashes are in [stack_v2_freeze.json](results/stack_v2_freeze.json). All per-spectrum measurements are in [stack_v2_full_test.json](results/stack_v2_full_test.json).
