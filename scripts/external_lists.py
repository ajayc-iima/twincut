"""External candidate lists without spectra: export them, digest a query file, and reassemble a query file.

The external query files hold spectra from MassBank and GNPS records. Those records carry their own licences, so the
query files are not redistributed. The candidate lists carry no such restriction and are deposited in
reference/candidates/. With them, the record identifiers in reference/<set>_queries.tsv and the public spectra, anyone
can rebuild the paper's query files and check them against the digests in data/README.md.

  python scripts/external_lists.py export massbank [--inchikey]
      data/queries/massbank.jsonl -> reference/candidates/massbank.molecules.tsv.gz (mol, smiles, pubchem_cid) and
      massbank.lists.tsv.gz (identifier, target_position, molecules in list order). Molecule numbers follow first
      appearance, as in scripts/ingest_queries.py. --inchikey adds an InChIKey column (needs RDKit).
  python scripts/external_lists.py digest data/queries/massbank.jsonl
      SHA-256 over the fields the pipeline reads, one canonical JSON line per query in file order: identifier,
      precursor m/z, adduct, instrument, collision energy, formula, m/z values, intensities, candidate SMILES, target
      position, InChIKey block.
  python scripts/external_lists.py assemble massbank spectra.jsonl out.jsonl
      Candidate lists + reference/massbank_queries.tsv + spectra (one JSON object per line: identifier, precursor_mz,
      mzs, intensities, taken from the MassBank or GNPS record of that identifier) -> a query file in the format of
      twoexpert/spectra.py. An assembled file whose digest matches data/README.md reproduces the paper exactly.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402
from twoexpert.spectra import read_queries  # noqa: E402

DEPOSIT = paths.REFERENCE / "candidates"


def _write_gz(path, text):
    """Deterministic gzip (no timestamp or file name in the header), so the deposit has stable checksums."""
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as f:
        f.write(text.encode("utf8"))


def _read_gz_tsv(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def export(name, inchikey=False):
    queries = read_queries(paths.data() / "queries" / f"{name}.jsonl")
    smiles, cid, conflicts = {}, {}, 0
    lists = io.StringIO()
    lists.write("identifier\ttarget_position\tmolecules\n")
    for q in queries:
        cids = q.get("cids") or [None] * len(q["smiles"])
        mols = []
        for s, c in zip(q["smiles"], cids):
            i = smiles.setdefault(s, len(smiles))
            if c is not None:
                if cid.setdefault(i, int(c)) != int(c):
                    conflicts += 1
            mols.append(str(i))
        lists.write(f"{q['identifier']}\t{q['target_index']}\t{' '.join(mols)}\n")
    keys = {}
    if inchikey:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        keys = {i: Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s, i in smiles.items()}
    table = io.StringIO()
    table.write("mol\tsmiles\tpubchem_cid" + ("\tinchikey" if inchikey else "") + "\n")
    for s, i in smiles.items():
        table.write(f"{i}\t{s}\t{cid.get(i, '')}" + (f"\t{keys[i]}" if inchikey else "") + "\n")
    DEPOSIT.mkdir(parents=True, exist_ok=True)
    _write_gz(DEPOSIT / f"{name}.molecules.tsv.gz", table.getvalue())
    _write_gz(DEPOSIT / f"{name}.lists.tsv.gz", lists.getvalue())
    print(f"{name}: {len(queries)} lists, {len(smiles)} molecules, {len(cid)} with a PubChem CID"
          f"{f', {conflicts} CID conflicts' if conflicts else ''}")


def _energy(x):
    return None if x in (None, "") else float(x)


def canonical(q):
    return json.dumps([str(q["identifier"]), float(q["precursor_mz"]), q["adduct"], q.get("instrument") or None,
                       _energy(q.get("collision_energy")), q["formula"], [float(x) for x in q["mzs"]],
                       [float(x) for x in q["intensities"]], list(q["smiles"]), int(q["target_index"]),
                       q.get("inchikey14", "")], separators=(",", ":"))


def digest(path):
    h = hashlib.sha256()
    for q in read_queries(path):
        h.update(canonical(q).encode("utf8") + b"\n")
    return h.hexdigest()


def assemble(name, spectra_path, out_path):
    molecules = {int(r["mol"]): r["smiles"] for r in _read_gz_tsv(DEPOSIT / f"{name}.molecules.tsv.gz")}
    with (paths.REFERENCE / f"{name}_queries.tsv").open(encoding="utf8") as f:
        meta = {r["identifier"]: r for r in csv.DictReader(f, delimiter="\t")}
    spectra = {str(s["identifier"]): s for s in read_queries(spectra_path)}
    missing = 0
    with open(out_path, "w", encoding="utf8") as out:
        for row in _read_gz_tsv(DEPOSIT / f"{name}.lists.tsv.gz"):
            ident = row["identifier"]
            if ident not in spectra:
                missing += 1
                continue
            m, s = meta[ident], spectra[ident]
            candidates = [molecules[int(i)] for i in row["molecules"].split()]
            q = dict(identifier=ident, precursor_mz=float(s["precursor_mz"]), adduct=m["adduct"],
                     instrument=m["instrument"] or None, collision_energy=_energy(m["collision_energy"]),
                     formula=m["formula"], mzs=[float(x) for x in s["mzs"]],
                     intensities=[float(x) for x in s["intensities"]], smiles=candidates,
                     inchikey14=m["inchikey14"], target_index=int(row["target_position"]))
            out.write(json.dumps(q) + "\n")
    print(f"{name}: wrote {out_path}" + (f"; {missing} queries without a spectrum were skipped" if missing else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("name")
    e.add_argument("--inchikey", action="store_true")
    d = sub.add_parser("digest")
    d.add_argument("path", type=Path)
    a = sub.add_parser("assemble")
    a.add_argument("name")
    a.add_argument("spectra", type=Path)
    a.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.command == "export":
        export(args.name, args.inchikey)
    elif args.command == "digest":
        print(digest(args.path))
    else:
        assemble(args.name, args.spectra, args.out)


if __name__ == "__main__":
    main()
