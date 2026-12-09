"""Create reproducibly selected validation cases for a chemistry reviewer.

Uses the initial completed models only. These cases never enter model training
or held-out evaluation. It does not assign chemical meaning to attention maps.
"""
import csv
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    cache = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(root.parents[1] / "work" / "massspecgym_data"))) / "cache"
    out = root / "chemistry_review"
    out.mkdir(exist_ok=True)
    names = ["dual_epoch3_full_val", "onepass_prior_pilot_full_val"]
    arrays = [np.load(root / "results" / f"{name}.scores.npz") for name in names]
    assert all(str(a["fold"]) == "val" for a in arrays)
    assert np.array_equal(arrays[0]["rows"], arrays[1]["rows"])
    success, unique = [], []
    for a in arrays:
        score = a["scores"]
        top = score.max(1)
        success.append((a["labels"] & (score == top[:, None])).any(1))
        unique.append((score == top[:, None]).sum(1) == 1)
    eligible = unique[0] & unique[1] & (arrays[0]["counts"] >= 8)
    strata = {"contrastive_only_correct": success[0] & ~success[1],
              "onepass_only_correct": ~success[0] & success[1],
              "both_incorrect": ~success[0] & ~success[1]}
    selected = []
    used = set()
    rng = np.random.default_rng(17)
    for kind, mask in strata.items():
        count = 0
        for index in rng.permutation(np.flatnonzero(mask & eligible)):
            query = int(arrays[0]["query_ids"][index])
            if query in used:
                continue
            selected.append((kind, int(index)))
            used.add(query)
            count += 1
            if count == 2:
                break
    metadata = {}
    needed_rows = {int(arrays[0]["rows"][i]) for _, i in selected}
    with (cache / "metadata.tsv").open(encoding="utf8", newline="") as handle:
        for row, values in enumerate(csv.DictReader(handle, delimiter="\t")):
            if row in needed_rows:
                metadata[row] = values
    candidate_ids = np.load(cache / "candidate_indices.npy", mmap_mode="r")
    offsets = np.load(cache / "candidate_offsets.npy", mmap_mode="r")
    peaks = np.load(cache / "peaks.npy", mmap_mode="r")
    cases, needed_molecules = [], set()
    for number, (kind, i) in enumerate(selected, 1):
        row = int(arrays[0]["rows"][i]); query = int(arrays[0]["query_ids"][i])
        lo, hi = offsets[query:query+2]
        ids = candidate_ids[lo:hi]
        predictions = [int(ids[a["scores"][i, :len(ids)].argmax()]) for a in arrays]
        needed_molecules.update(predictions)
        case = dict(case=number, category=kind, spectrum_row=row, query=query,
                    candidates=len(ids), metadata=metadata[row], prediction_molecule_ids=predictions,
                    selection="seed-17 random distinct molecules within predefined correctness strata; unique top scores; at least 8 candidates")
        cases.append(case)
        spectrum = peaks[row, 1:]
        spectrum = spectrum[spectrum[:, 0] > 0]
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.vlines(spectrum[:, 0], 0, spectrum[:, 1], color="#185b79", linewidth=1.2)
        ax.set(xlabel="m/z", ylabel="Relative intensity", ylim=(0, 1.12),
               title=f"Case {number}: {metadata[row]['formula']} | {metadata[row]['adduct']} | validation")
        for mz, intensity in spectrum[np.argsort(spectrum[:, 1])[-5:]]:
            ax.annotate(f"{mz:.3f}", (mz, intensity), xytext=(0, 4), textcoords="offset points", fontsize=7, ha="center")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"case_{number}_spectrum.png", dpi=160)
        plt.close(fig)
    smiles = {}
    with (cache / "molecule_smiles.jsonl").open(encoding="utf8") as handle:
        for index, line in enumerate(handle):
            if index in needed_molecules:
                smiles[index] = json.loads(line)
            if len(smiles) == len(needed_molecules):
                break
    for case in cases:
        case["prediction_smiles"] = [smiles[index] for index in case["prediction_molecule_ids"]]
    (out / "cases.json").write_text(json.dumps(dict(fold="val", models=names, cases=cases), indent=2))
    text = ["# Chemistry review packet", "", "Six validation examples selected reproducibly, including failures. These are illustrative cases from early models; they are not an unbiased accuracy estimate or held-out evidence.", "",
            "The task is to distinguish candidates with a supplied molecular formula from one MS/MS spectrum. Absolute stereochemistry is outside the two-dimensional identity metric. Peak plots show the top 60 retained measured peaks, excluding the extra precursor token.", "",
            "For each case, assess whether the leading peaks and plausible neutral losses can discriminate the structures; whether protonation/adduct, collision energy and instrument conditions change that interpretation; and whether the benchmark label is defensible. Record uncertainty and alternative assignments. No fragment assignments have been asserted by the model.", "",
            "The reviewer can focus on organic structure elucidation and MS interpretation; instrument-specific fragmentation claims may need an MS/MS specialist. This packet has not been sent to anyone.", ""]
    for case in cases:
        number = case["case"]; m = case["metadata"]
        text.extend([f"## Case {number}: {case['category'].replace('_', ' ')}", "",
                     f"{m['identifier']}; {case['candidates']} candidates; {m['instrument_type']}; collision-energy field: {m['collision_energy'] or 'missing'}.", "",
                     f"![Spectrum](case_{number}_spectrum.png)", "", f"![Candidate structures](case_{number}_structures.svg)", "",
                     f"Correct structure: `{m['smiles']}`", "",
                     f"Contrastive prediction: `{case['prediction_smiles'][0]}`", "",
                     f"One-pass prediction: `{case['prediction_smiles'][1]}`", "",
                     "Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.", ""])
    (out / "REVIEW_PACKET.md").write_text("\n".join(text), encoding="utf8")
    print(json.dumps(dict(output=str(out), cases=len(cases), test_used=False)))


if __name__ == "__main__":
    main()
