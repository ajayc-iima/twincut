# Architecture analysis checked on 17 November 2026

The current implementation tests repeated candidate-conditioned attention. It does **not** establish an explicit, chemically validated peak-to-fragment-to-molecule hierarchy. The eight latent vectors are learned computational summaries, not labelled chemical fragments. These distinctions should be preserved in the course presentation.

## Different design axes

| Design idea | Meaning | Relevance to this project |
|---|---|---|
| Hierarchy | Represent information at several levels of granularity | Connect peaks, groups of spectral evidence, structural motifs and complete candidates |
| Attention | Let representations retrieve information from other representations | Model relationships between peaks and candidate features |
| Recurrence | Reuse computation to update a representation repeatedly | The existing one-pass/four-pass controlled comparison |
| Mixture of experts | Learn routing between specialised subnetworks | Potential specialisation by spectral patterns or acquisition conditions; specialisation must be measured |
| Weight-space learning | Learn representations or generators over network parameters | Needs a model-weight dataset or a separate adaptation experiment |
| Weight-space programming | Read or edit a network's parameters as a program | An emerging capability to investigate separately; no demonstrated MassSpecGym advantage in the sources checked |

A standard ViT does not automatically build a chemical hierarchy. Swin is a concrete hierarchical vision architecture, using local windows and merging across scales. For spectra, nearby m/z values are not equivalent to adjacent image pixels: physically relevant mass differences can connect widely separated peaks. Copying image windows unchanged is therefore a hypothesis requiring a control. [Swin](https://arxiv.org/abs/2103.14030).

Chemformer learns molecular representations by denoising SMILES with a BART model. Its documented downstream tasks include reaction prediction, retrosynthesis and molecular properties. Chemical-language pretraining does not supply verified peak-to-fragment correspondences. [Authors' implementation](https://github.com/MolecularAI/Chemformer).

## Relevant recent work

- **MM-Spectrum**, arXiv 27 August 2026, reports modality-aware sparse expert routing for multispectral molecular structure elucidation. Its use of multiple modalities differs from our single-MS/MS candidate-retrieval setup. It rules out a blanket novelty claim for "MoE in chemistry." [Paper](https://arxiv.org/abs/2608.27286).
- **Mixed-condition molecular identification**, revised 21 September 2026, compares concatenation and MoE fusion using simulated MS/IR/NMR measurements, including degraded and mismatched inputs. The authors attribute their principal improvement to the training strategy. Its reported scores are not MassSpecGym reference scores. [Paper](https://arxiv.org/abs/2609.14360).
- **SpecRoFormer**, published 30 October 2026, uses relative spectral modelling and fragmentation-aware augmentation. Its reported task is spectrum retrieval with external-dataset generalisation. This makes relative peak modelling relevant prior work, while requiring a task/protocol check before importing any numerical comparison. [Publisher](https://pubs.acs.org/doi/10.1021/acs.analchem.6c03195).
- **WeightCLIP**, ICML 2026, aligns dataset and network-weight representations using contrastive learning. It is relevant to model generation/adaptation rather than direct spectral hierarchy. [Proceedings](https://proceedings.mlr.press/v306/asefaw26a.html).
- **Sparks of Weight-Space Programming**, authors' report dated 2 November 2026, explores direct reading/editing of neural weights. **WeightBench**, submitted 13 November, reports strengths on small-network tasks and limitations on harder edits. These are evidence for an emerging capability, not evidence of improved molecular retrieval. [Authors' report](https://rikiyat.github.io/blog/weight-space-programming/), [benchmark preprint](https://arxiv.org/abs/2611.18553).

## Chemistry-driven architectural hypothesis

A useful explicit hierarchy would connect:

1. High-resolution peak features and relative mass relationships.
2. Learned groups of spectral evidence, without calling them confirmed fragments.
3. The structural motifs that distinguish competing formula-matched candidates.
4. A final candidate ranking.

The key question is whether the model attends to evidence that distinguishes the candidates, rather than reinforcing a common-molecule preference. Candidate structures allow motif descriptors to be derived without new wet-lab labels. However, MassSpecGym does not provide a verified fragment assignment for every observed peak. Chemically meaningful interpretation therefore requires independent validation; attention visualisation alone is insufficient.

This is an architectural recommendation and novelty hypothesis, **not an implemented or benchmark-winning result**. Hierarchical representations, molecular transformers, recurrent refinement and MoE all have prior work. Any novelty claim must concern a precise mechanism and comparison, not a broad first application of these concepts to chemistry.

## What our current measurements imply

The epoch-three contrastive reference achieved 13.320% full-validation Hit@1, falling to 10.314% after within-mass/adduct spectral shuffling with query context retained. The corresponding expected random-tie values were 12.590% and 9.640%. This suggests both spectral use and substantial residual dependence on other information. It does not identify every source of that residual performance.

That observation motivates the bounded supplementary training comparison recorded in `EXECUTION_PROTOCOL.md`: a structural auxiliary objective, with and without confusing alternatives drawn from other measured training molecules of the same formula. This isolates a data/objective intervention before claiming that a larger architecture has solved the problem. It does not replace or erase the recurrent model's results.

Final claims must separately state: held-out retrieval accuracy; whether recurrence helped; whether a hierarchy was actually implemented; whether spectral-dependence diagnostics improved; and which published reference, if any, was surpassed. No test result has been used in this analysis.
