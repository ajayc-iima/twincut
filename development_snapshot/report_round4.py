"""Build the round-four report from completed runs."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def load(name):return json.loads((root/"results"/(name+".json")).read_text())
d=load("duel4_exact")
p=load("gemini_prior4_exact")
c=load("duel4_combined")
s=load("duel4_swapped")
a=[("Reproduced augmented MIST",[.4030530873,.5887445887,.7302346776]),
   ("Frozen round-three neural ranker",d["previous"][1:]),("Spectral comparison",d["duel"][1:]),
   ("Candidate typicality",p["new"]),("Both corrections (exploratory)",c["duel"][1:])]
lines=["# Re-evaluating the Gemini changes on the published candidate pool","",
       "All methods ranked the same 17,556 spectra against the exact Table 3 candidate lists, using the paper's reverse NumPy 1.24 sorting convention. The previous neural model and its training source matched their frozen SHA-256 hashes.","",
       "| Method | Hit@1 | Hit@5 | Hit@20 |","|---|---:|---:|---:|"]
for name,vals in a:lines.append("| "+name+" | "+" | ".join(f"{x:.2%}" for x in vals)+" |")
lines+=["","## Where the improvement came from","",
        "Gemini's diagnostic computes how typical a structure is among the supplied candidates from their Morgan fingerprints alone. On the distributed v1.5 test lists this scored 21.27% top-one under uniform tie resolution. The prior measures the composition of the retrieval database; it needs no measured spectrum. We fitted its additive coefficient on out-of-fold validation scores, separately for lists below 256 and lists of exactly 256.","",
        "The spectral comparison takes the previous model's leading 12 candidates, including ties. For each competing pair it compares predicted fingerprint probabilities on bits present in only one member. It averages these pairwise differences over the distinct shortlisted fingerprints, rewarding a candidate when the measured spectrum supports its distinguishing substructures. Validation selected the correction weight before the exact-paper evaluation.","",
        f"The spectral correction added {d['extra_correct']} top-one identifications on the exact lists. The paired 95% molecule-bootstrap interval for its gain was {100*d['paired_gain95'][0]:+.2f} to {100*d['paired_gain95'][1]:+.2f} points. Replacing only this correction's fingerprint prediction with another acquisition's prediction from the same broad precursor-mass/adduct group yielded {s['duel'][1]:.2%} top-one. The underlying neural scores stayed fixed. Donors can include replicate spectra of the same molecule.","",
        f"The combined result added {c['extra_correct']} top-one hits versus round three. Its paired 95% interval was {100*c['paired_gain95'][0]:+.2f} to {100*c['paired_gain95'][1]:+.2f} points. We tested the combination after seeing the individual test results. Both coefficients remained fixed. This exploratory follow-up and the previous rounds reused the public test set. The intervals describe variation across molecules for these fixed systems.","",
        "A second v1.5 check reran Gemini's candidate-assignment control in small batches. The round-three model scored 50.39% under uniform ties, 37.44% when both whitening inputs were zeroed, and 3.26% when all channels except the learned structural prior were jointly reassigned among candidates. The last intervention breaks score-to-candidate correspondence, including candidate-dependent components of those channels. It does not isolate the causal effect of removing the measured spectrum.","",
        "## Reproduce","",
        "Use the checked project data and checkpoints described in [the method guide](ROUND2_METHOD.md). From the project directory, run the following with the native Python environment. The Gemini script prepares the two candidate-norm caches used for fitting the typicality correction.","","~~~powershell","python eval_run_b.py","python gemini_streamed_controls.py","python duel4.py","python gemini_prior4.py","python compose4.py","python -c \"import duel4,json; duel4.run('paper',json.loads((duel4.R/'duel4_freeze.json').read_text())['chosen'],swap=True)\"","python report_round4.py","~~~"]
(root/"ROUND4_RESULT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
