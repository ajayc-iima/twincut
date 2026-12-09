# Data

Everything under `data/` is downloaded or generated, and git ignores it. Set `TWOEXPERT_DATA` to keep it elsewhere.

| What | Source | Where it goes |
|---|---|---|
| MassSpecGym v1.5 spectra and formula-matched candidate lists | Hugging Face `roman-bushuiev/MassSpecGym`, revision `018a9542378725cf5620423f930608730c36dd8c` (downloaded and checksummed by `scripts/prepare_massspecgym.py`) | `raw/`, then `massspecgym/` |
| MIST checkpoint `mist_msg_aug.ckpt` (sha256 `9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177`) | Zenodo [10.5281/zenodo.23303289](https://doi.org/10.5281/zenodo.23303289) | `raw/` |
| MIST compact features for MassSpecGym (`msg_compact.tar.gz`, sha256 `a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35`) | same Zenodo record | unpack anywhere and pass the fold folder to `score_mist.py --compact` |
| MassBank external queries | MassBank release 2026.11 (`MassBank_NISTformat.msp`) | a query file for `scripts/ingest_queries.py` |
| GNPS external queries | GNPS public library export `ALL_GNPS_NO_PROPOGATED.json` (27 November 2026), with PubChem same-formula decoys | as above |

## External query sets

`reference/massbank_queries.tsv`, `reference/gnps_queries.tsv` and `reference/gnps_fresh_queries.tsv` list every query used in the paper. Each row gives the identifier (MassBank accession or GNPS CCMSLIB id), ion type, instrument, collision energy, formula, InChIKey first block, number of candidates, and whether the molecule is in MIST's four-million-molecule augmentation set. The query files themselves (spectra plus candidate SMILES) have these sha256 digests:

- MassBank: `6b01d5021bb8ba2147761cc7e3f2ed3205aef49fcd3f700ba5e711979f2f2db2` (2,536 queries)
- GNPS: `061618ba93818509386526bad72669444d9b53bda2bf7b1e0d65f7e15bd50d5b` (5,822 queries, of which 5,162 form the primary set)
- GNPS fresh set: `45e123fcb989b75dc19b093da65b4a6c0271f321bc5ae863e8e6a8dc59299e32` (5,653 queries, of which 5,074 form the primary set; identifiers in `reference/gnps_fresh_queries.tsv`)

For local reproduction, place checksum-matched files at `data/queries/massbank.jsonl`, `data/queries/gnps.jsonl` and `data/queries/gnps_fresh.jsonl`. These files are present in the authoring workspace and are ignored by Git. Public deposit of the spectra is pending review of the source libraries' record-level licences.

### Candidate lists and rebuilding the query files

The candidate lists are deposited without spectra in `reference/candidates/`. Checksums are in `reference/candidates/SHA256SUMS`.

- `<set>.molecules.tsv.gz` has one row per candidate molecule: `mol`, `smiles`, and `pubchem_cid` for the GNPS sets. Molecules are numbered in order of first appearance, as `ingest_queries.py` numbers them.
- `<set>.lists.tsv.gz` has one row per query: `identifier`, `target_position`, and `molecules` (the list in scored order).

MassBank decoys are MassSpecGym pool molecules, so they have no CID column. The candidate lists of the MassBank-with-PubChem-decoys secondary set are not in this workspace and are not deposited.

To rebuild a query file, take precursor m/z, m/z values and intensities for each listed record (MassBank accession or GNPS CCMSLIB id) and write them as JSON lines with `identifier`, `precursor_mz`, `mzs` and `intensities`. Then run:

```
python scripts/external_lists.py assemble massbank spectra.jsonl data/queries/massbank.jsonl
python scripts/external_lists.py digest data/queries/massbank.jsonl
```

The digest covers exactly the fields the pipeline reads. A rebuilt file reproduces the paper's external results if its digest matches:

- MassBank: `42e2f7ed28019a56b96c25f72f8c0c424bb921312acd5fdeae1964c429846ea0`
- GNPS: `448bcbb660c60b029c075cfad2d77f68ad5e9c5112c06e363a4c7b2953b2db32`
- GNPS fresh set: `11fff1af4e2885f709017de56593c31eace10b0c116538abd1d0dd1d2f296800`

The authors' query files have these digests, and reassembling them from the deposited lists reproduces the digests exactly.

Rebuilt on Linux, the MassBank and GNPS pipelines (ingest, libraries, scoring, frozen cascade) reproduce the published Hit@1 to every digit, per spectrum and per molecule. On MassBank the per-spectrum hits were also checked one by one and are identical. Single-bond scores differ by up to 9e-4 across platforms because the network's basis is rounded to float16. On GNPS this moves two shortlist cells in one list, which affects no target.

### Selection rules

All three sets apply the same filters:

- Positive-mode ESI MS2 from Orbitrap or Q-TOF instruments, ion type [M+H]+ or [M+Na]+.
- One neutral organic structure of at most 1,000 Da, with elements limited to C, H, N, O, P, S, F, Cl, Br and I.
- Recorded precursor m/z within max(0.01 Da, 20 ppm) of the structure plus adduct.
- At least one peak below precursor − 1.5 Da.
- First InChIKey block absent from every MassSpecGym fold.

Each spectrum keeps the 60 most intense peaks in m/z 10-1,000 plus the precursor peak, scaled to a maximum of 1; the forward model uses only retained peaks below precursor − 1.5 Da. Candidate lists are permuted with `default_rng(2612)`.

MassBank decoys are MassSpecGym pool molecules with the same formula, deduplicated by InChIKey block, with at most 255 drawn using `default_rng(2611)`.

GNPS selection:

- One spectrum is kept per (molecule, adduct, instrument, top-5 peaks).
- 1,000 molecules with an [M+Na]+ spectrum and 1,000 [M+H]+-only molecules are drawn with `default_rng(2613)`.
- No library supplies more than 30% of either half, and each molecule and adduct has at most 4 spectra.
- Decoys are PubChem molecules with the same formula.
- GNPS molecules in MIST's augmentation set were removed from the primary set before scoring. The match is on InChIKey block against `MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv`.
- The fresh GNPS set uses the same export and rules with `default_rng(2614)`, and excludes every molecule of the MassBank set and of the first GNPS set. Its tests were pre-registered (`results/fresh_gnps_preregistration.json`) before any system was scored on it.

## Layout written by the pipeline

For the supplemental checks, `review2_checks.py` takes the official test library arrays (`pool.npy` and `fp.npy`) through `--test-library` and the sodium-only validation scores through `--sodium-only-scores`. The test spectrum scores are read from `scores/test.npz`. `review_checks.py --two-bond-variants` can also use a retrained checkpoint in `retrain/forward_two_bond_seed1051.pt`.

```
massspecgym/                folds, metadata, peaks, candidate sets, molecule table, fingerprints
<external>/                 queries.npz, molecules.jsonl, fingerprints_packed.npy
libraries/<split>/bonds     single-bond fragment hypotheses
libraries/<split>/pairs     two-bond fragment tokens
training/bundle.npz         match tables of all training pairs
mist/<split>_posterior.npy  MIST fingerprint posteriors
scores/<split>.npz          per-candidate score arrays used by fusion and evaluation
```
