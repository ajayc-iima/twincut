"""Finish a fixed campaign: validation selection, freeze, test, and statistics.

This script never optimizes against test results. It runs only the experiment
family specified here, and preserves a completed frozen selection on restart.
The final scientific interpretation still requires reviewing actual outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import atomic_json

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "final_selection.json"
STATUS = RESULTS / "finalization_status.json"
MODELS = [
    ("binned_basic", "runs/binned_pilot/best.pt", "binned_basic_audited_full_val"),
    ("binned_formula", "references/binned_formula_prior.pt", "binned_formula_audited_full_val"),
    ("dual_epoch3", "references/dual_epoch3.pt", "dual_epoch3_audited_full_val"),
    ("dual_epoch6", "references/dual_epoch6.pt", "dual_epoch6_full_val"),
    ("onepass_prior_pilot", "runs/onepass_prior_pilot/best.pt", "onepass_prior_audited_full_val"),
    ("dual_prior_s1_s17", "runs/dual_prior_s1_s17/best.pt", "dual_prior_s1_s17_full_val"),
    ("dual_prior_r4_s17", "runs/dual_prior_r4_s17/best.pt", "dual_prior_r4_s17_full_val"),
    ("dual_multitask_s17", "runs/dual_multitask_s17/best.pt", "dual_multitask_s17_full_val"),
    ("dual_hardnegative_s17", "runs/dual_hardnegative_s17/best.pt", "dual_hardnegative_s17_full_val"),
]
FUSIONS = [
    ("fusion_dual6_onepass", "dual_epoch6_full_val", "onepass_prior_audited_full_val", "dual_epoch6", "onepass_prior_pilot"),
    ("fusion_dual6_hardnegative", "dual_epoch6_full_val", "dual_hardnegative_s17_full_val", "dual_epoch6", "dual_hardnegative_s17"),
]


def execute(name, command):
    atomic_json(STATUS, dict(phase=name, command=command, complete=False))
    print("START", name, flush=True)
    subprocess.run(command, check=True, cwd=ROOT)
    print("FINISH", name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-queue", required=True)
    parser.add_argument("--gpu-python", required=True)
    args = parser.parse_args()
    native = sys.executable
    gpu = str(Path(args.gpu_python).resolve())
    queue_path = Path(args.wait_for_queue).resolve()
    queue = json.loads(queue_path.read_text())
    state_path = queue_path.with_suffix(".status.json")
    atomic_json(STATUS, dict(phase="waiting_for_training_campaign", complete=False, queue=str(queue_path)))
    print("Waiting for the registered training/validation campaign", flush=True)
    while True:
        try:
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
        except json.JSONDecodeError:
            # The queue's small status write may briefly be in progress.
            time.sleep(1)
            continue
        if state.get("failed"):
            raise RuntimeError("Training campaign failed; finalization stopped")
        if not state.get("active") and len(state.get("completed", [])) == len(queue["jobs"]):
            break
        time.sleep(10)
    if not SELECTION.exists():
        for name, first, second, _, _ in FUSIONS:
            config = RESULTS / f"{name}.json"
            scores = [str(RESULTS / f"{stem}.scores.npz") for stem in (first, second)]
            if not config.exists():
                execute(name+"_validation_fit", [native, str(ROOT/"ensemble_scores.py"), "fit", "--scores", *scores, "--config", str(config)])
            execute(name+"_validation_evaluation", [native, str(ROOT/"ensemble_scores.py"), "evaluate", "--scores", *scores,
                    "--config", str(config), "--output", str(RESULTS/f"{name}_full_val.json")])
        candidates = []
        for name, _, validation in MODELS:
            report = json.loads((RESULTS/f"{validation}.json").read_text())["summary"]
            candidates.append(dict(name=name, validation_expected_tie_hit1=report["expected_tie_hit@1"], validation_hit1=report["hit@1"]))
        for name, *_ in FUSIONS:
            report = json.loads((RESULTS/f"{name}_full_val.json").read_text())["summary"]
            candidates.append(dict(name=name, validation_expected_tie_hit1=report["expected_tie_hit@1"], validation_hit1=report["hit@1"]))
        primary = max(candidates, key=lambda c:c["validation_expected_tie_hit1"])
        atomic_json(RESULTS/"primary_selection.json", dict(primary=primary, candidates=candidates,
                    criterion="Highest full-validation expected random-tie Hit@1 among the registered models/fusions", test_used=False))
        rationale = ("Select the accuracy system by full-validation expected random-tie Hit@1; primary selected system: "
                     +primary["name"]+". Preserve R4 versus S1 and hard-negative versus multitask-control comparisons. "
                     "All nine checkpoints and two validation-fitted fusion rules are frozen before any test evaluation. "
                     "One training seed; no claim of overall state of the art or confirmed chemical hierarchy.")
        execute("freeze_selection", [native, str(ROOT/"freeze_selection.py"), "--checkpoints", *[str(ROOT/cp) for _,cp,_ in MODELS],
                "--validation-results", *[str(RESULTS/f"{val}.json") for _,_,val in MODELS],
                "--fusion-configs", *[str(RESULTS/f"{name}.json") for name,*_ in FUSIONS],
                "--output", str(SELECTION), "--rationale", rationale])
    selection = json.loads(SELECTION.read_text())
    chosen = json.loads((RESULTS/"primary_selection.json").read_text())["primary"]["name"]
    model_paths = {name:ROOT/cp for name,cp,_ in MODELS}
    def evaluate_model(name, shuffle=False):
        cp = model_paths[name]
        sha = hashlib.sha256(cp.read_bytes()).hexdigest()
        if sha not in selection["checkpoint_sha256"]:
            raise ValueError("Model differs from the frozen selection")
        suffix = "shuffled_full_test" if shuffle else "full_test"
        output = RESULTS/f"{name}_{suffix}.json"
        if output.exists():
            existing = json.loads(output.read_text())["summary"]
            if existing.get("checkpoint_sha256") != sha or existing.get("fold") != "test" or bool(existing.get("shuffle_spectra")) != shuffle:
                raise ValueError("Existing test result does not match this frozen evaluation")
            return
        cmd = [gpu, "-u", str(ROOT/"experiment.py"), "evaluate", "--checkpoint", str(cp), "--fold", "test",
               "--selection", str(SELECTION), "--output", str(output), "--device", "dml", "--threads", "2", "--batch-size", "32"]
        if shuffle:
            cmd.append("--shuffle-spectra")
        execute(name+"_"+suffix, cmd)
    for name,_,_ in MODELS:
        evaluate_model(name)
    for name,_,_,first,second in FUSIONS:
        execute(name+"_test_fusion", [native, str(ROOT/"ensemble_scores.py"), "evaluate", "--scores",
                str(RESULTS/f"{first}_full_test.scores.npz"), str(RESULTS/f"{second}_full_test.scores.npz"),
                "--config", str(RESULTS/f"{name}.json"), "--selection", str(SELECTION), "--output", str(RESULTS/f"{name}_full_test.json")])
    chosen_fusion = next((f for f in FUSIONS if f[0] == chosen), None)
    if chosen_fusion:
        _,_,_,first,second = chosen_fusion
        for name in (first, second):
            evaluate_model(name, shuffle=True)
        execute(chosen+"_shuffled_test", [native, str(ROOT/"ensemble_scores.py"), "evaluate", "--scores",
                str(RESULTS/f"{first}_shuffled_full_test.scores.npz"), str(RESULTS/f"{second}_shuffled_full_test.scores.npz"),
                "--config", str(RESULTS/f"{chosen}.json"), "--selection", str(SELECTION), "--output", str(RESULTS/f"{chosen}_shuffled_full_test.json")])
    else:
        evaluate_model(chosen, shuffle=True)
    pairs = [("dual_prior_s1_s17", "dual_prior_r4_s17", "r4_vs_s1_test"),
             ("dual_multitask_s17", "dual_hardnegative_s17", "hardnegative_vs_control_test"),
             ("dual_epoch6", chosen, "primary_vs_dual6_test")]
    for baseline, proposed, name in pairs:
        execute(name, [native, str(ROOT/"compare_results.py"), "--baseline", str(RESULTS/f"{baseline}_full_test.json"),
                "--proposed", str(RESULTS/f"{proposed}_full_test.json"), "--output", str(RESULTS/f"{name}.json")])
    execute("primary_test_statistics", [native, str(ROOT/"summarize_evaluation.py"), "--evaluation", str(RESULTS/f"{chosen}_full_test.json"),
            "--output", str(RESULTS/"primary_test_statistics.json")])
    execute("plots", [native, str(ROOT/"plot_results.py")])
    execute("report", [native, str(ROOT/"update_report.py")])
    atomic_json(STATUS, dict(phase="complete", complete=True, primary_selected_on_validation=chosen,
                            selection=str(SELECTION), report=str(ROOT/"RESULTS.md")))
    print("Finished frozen held-out evaluation; review measured results before making claims.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        atomic_json(STATUS, dict(phase="failed", complete=False, error=repr(error)))
        raise
