# Development snapshot

This directory is a verbatim snapshot of the earlier development repository
[`ajayc-iima/massspecgym-fragment-reranking`](https://github.com/ajayc-iima/massspecgym-fragment-reranking),
taken from branch `main` at commit `797b4ab55a1851d3f5d3740cf0d4f06f87a4bf90` on 2026-12-08.
It is archived here so that the TwinCut repository is self-contained: the
40-weight ensemble used as an internal upper baseline, and the first two
external looks, were developed there before this repository existed.

Included: every top-level source file and document, `chemistry_review/`,
`chemistry_review_v2/`, `demo/`, `figures/` and `references/` (the model
checkpoints used by the ensemble channels).

Excluded: `.git/` and `results/` (281 MB of generated score matrices and
evaluation records). Those remain in the upstream repository. The TwinCut
repository ships the ensemble's per-spectrum outcomes that the paper uses.
The one exception is the ensemble's frozen rule,
`results/stack_v2_freeze.json`, copied here as `ensemble_freeze.json`.

The code here is unchanged from upstream; it is kept for provenance and for
rebuilding the ensemble channels, not as part of the TwinCut pipeline. The
upstream repository has no license file; all of this code is from the same
project.
