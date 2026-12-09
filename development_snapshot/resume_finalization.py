"""Resume finalization from where finish_experiment.py left off.

Runs all remaining test evaluations, fusion evaluations, shuffled evaluations,
comparisons, statistics, plots and report update — skipping anything already done.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "final_selection.json"
STATUS = RESULTS / "finalization_status.json"

GPU_PYTHON = str(Path(sys.executable).resolve().parent / "python.exe")
# Use the DirectML python explicitly
DML_PYTHON = r"c:\Users\chou_\Documents\Codex\2026-11-16\let\work\dml_python_x64\python.exe"
NATIVE = sys.executable

MODELS = [
    ("binned_basic",          "runs/binned_pilot/best.pt",          "binned_basic_audited_full_val"),
    ("binned_formula",        "references/binned_formula_prior.pt", "binned_formula_audited_full_val"),
    ("dual_epoch3",           "references/dual_epoch3.pt",          "dual_epoch3_audited_full_val"),
    ("dual_epoch6",           "references/dual_epoch6.pt",          "dual_epoch6_full_val"),
    ("onepass_prior_pilot",   "runs/onepass_prior_pilot/best.pt",   "onepass_prior_audited_full_val"),
    ("dual_prior_s1_s17",     "runs/dual_prior_s1_s17/best.pt",    "dual_prior_s1_s17_full_val"),
    ("dual_prior_r4_s17",     "runs/dual_prior_r4_s17/best.pt",    "dual_prior_r4_s17_full_val"),
    ("dual_multitask_s17",    "runs/dual_multitask_s17/best.pt",   "dual_multitask_s17_full_val"),
    ("dual_hardnegative_s17", "runs/dual_hardnegative_s17/best.pt","dual_hardnegative_s17_full_val"),
]
FUSIONS = [
    ("fusion_dual6_onepass",     "dual_epoch6_full_val", "onepass_prior_audited_full_val", "dual_epoch6", "onepass_prior_pilot"),
    ("fusion_dual6_hardnegative","dual_epoch6_full_val", "dual_hardnegative_s17_full_val", "dual_epoch6", "dual_hardnegative_s17"),
]

sys.path.insert(0, str(ROOT))
from experiment import atomic_json


def run(label, cmd):
    print(f"\n=== START {label} ===", flush=True)
    atomic_json(STATUS, dict(phase=label, command=[str(c) for c in cmd], complete=False))
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)
    print(f"=== FINISH {label} ===", flush=True)


def evaluate_model(name, shuffle=False):
    selection = json.loads(SELECTION.read_text())
    cp = ROOT / dict((n, cp) for n, cp, _ in MODELS)[name]
    sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    assert sha in selection["checkpoint_sha256"], f"SHA mismatch for {name}"
    suffix = "shuffled_full_test" if shuffle else "full_test"
    output = RESULTS / f"{name}_{suffix}.json"
    if output.exists():
        existing = json.loads(output.read_text()).get("summary", {})
        if existing.get("checkpoint_sha256") == sha and existing.get("fold") == "test" and bool(existing.get("shuffle_spectra")) == shuffle:
            print(f"SKIP {name}_{suffix} (already done)", flush=True)
            return
    cmd = [DML_PYTHON, "-u", str(ROOT / "experiment.py"), "evaluate",
           "--checkpoint", str(cp), "--fold", "test",
           "--selection", str(SELECTION), "--output", str(output),
           "--device", "dml", "--threads", "2", "--batch-size", "32"]
    if shuffle:
        cmd.append("--shuffle-spectra")
    run(f"{name}_{suffix}", cmd)


def main():
    chosen = json.loads((RESULTS / "primary_selection.json").read_text())["primary"]["name"]
    print(f"Primary selected model: {chosen}", flush=True)

    # 1. Test-set evaluation for all individual models
    for name, _, _ in MODELS:
        evaluate_model(name)

    # 2. Fusion test evaluations
    for name, _, _, first, second in FUSIONS:
        output = RESULTS / f"{name}_full_test.json"
        if output.exists():
            print(f"SKIP {name}_full_test (already done)", flush=True)
        else:
            run(f"{name}_test_fusion", [
                NATIVE, str(ROOT / "ensemble_scores.py"), "evaluate",
                "--scores",
                str(RESULTS / f"{first}_full_test.scores.npz"),
                str(RESULTS / f"{second}_full_test.scores.npz"),
                "--config", str(RESULTS / f"{name}.json"),
                "--selection", str(SELECTION),
                "--output", str(output),
            ])

    # 3. Shuffled test for primary (fusion or single model)
    chosen_fusion = next((f for f in FUSIONS if f[0] == chosen), None)
    if chosen_fusion:
        _, _, _, first, second = chosen_fusion
        for name in (first, second):
            evaluate_model(name, shuffle=True)
        shuffled_out = RESULTS / f"{chosen}_shuffled_full_test.json"
        if not shuffled_out.exists():
            run(f"{chosen}_shuffled_test", [
                NATIVE, str(ROOT / "ensemble_scores.py"), "evaluate",
                "--scores",
                str(RESULTS / f"{first}_shuffled_full_test.scores.npz"),
                str(RESULTS / f"{second}_shuffled_full_test.scores.npz"),
                "--config", str(RESULTS / f"{chosen}.json"),
                "--selection", str(SELECTION),
                "--output", str(shuffled_out),
            ])
        else:
            print(f"SKIP {chosen}_shuffled_test (already done)", flush=True)
    else:
        evaluate_model(chosen, shuffle=True)

    # 4. Pairwise comparisons
    pairs = [
        ("dual_prior_s1_s17",   "dual_prior_r4_s17",     "r4_vs_s1_test"),
        ("dual_multitask_s17",  "dual_hardnegative_s17", "hardnegative_vs_control_test"),
        ("dual_epoch6",         chosen,                  "primary_vs_dual6_test"),
    ]
    for baseline, proposed, name in pairs:
        output = RESULTS / f"{name}.json"
        if output.exists():
            print(f"SKIP {name} (already done)", flush=True)
        else:
            run(name, [
                NATIVE, str(ROOT / "compare_results.py"),
                "--baseline", str(RESULTS / f"{baseline}_full_test.json"),
                "--proposed", str(RESULTS / f"{proposed}_full_test.json"),
                "--output", str(output),
            ])

    # 5. Statistics
    stats_out = RESULTS / "primary_test_statistics.json"
    if not stats_out.exists():
        run("primary_test_statistics", [
            NATIVE, str(ROOT / "summarize_evaluation.py"),
            "--evaluation", str(RESULTS / f"{chosen}_full_test.json"),
            "--output", str(stats_out),
        ])
    else:
        print("SKIP primary_test_statistics (already done)", flush=True)

    # 6. Plots and report
    run("plots",  [NATIVE, str(ROOT / "plot_results.py")])
    run("report", [NATIVE, str(ROOT / "update_report.py")])

    atomic_json(STATUS, dict(
        phase="complete", complete=True,
        primary_selected_on_validation=chosen,
        selection=str(SELECTION),
        report=str(ROOT / "RESULTS.md"),
    ))
    print("\nFinalization complete. Review RESULTS.md before making claims.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        atomic_json(STATUS, dict(phase="failed", complete=False, error=repr(err)))
        raise
