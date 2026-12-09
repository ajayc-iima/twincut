"""Plot measured validation/test results without mixing the two folds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
figures = root / "figures"
figures.mkdir(exist_ok=True)
register = [
    ("Binned fingerprint", "binned_basic"),
    ("Larger fingerprint + context", "binned_formula"),
    ("Contrastive reference (epoch 3)", "dual_epoch3"),
    ("Contrastive reference (epoch 6)", "dual_epoch6"),
    ("One pass + fingerprint prior", "onepass_prior_pilot"),
    ("Four passes + fingerprint prior", "recursive_prior_pilot"),
    ("One pass + contrastive prior", "dual_prior_s1_s17"),
    ("Four passes + contrastive prior", "dual_prior_r4_s17"),
    ("Multitask contrastive control", "dual_multitask_s17"),
    ("Measured same-formula negatives", "dual_hardnegative_s17"),
    ("Contrastive + one-pass mixture", "fusion_dual6_onepass"),
    ("Contrastive + hard-negative mixture", "fusion_dual6_hardnegative"),
    ("Structure-only decoy prior", "structure_prior_v2"),
    ("Neighbour prototype transfer", "nn_transfer"),
    ("Candidate rerank ensemble (Stack v2)", "stack_v2"),
    ("Round 3 Neural Refiner (15 experts)", "round3_test"),
]
for fold in ["val", "test"]:
    records = []
    for label, prefix in register:
        path = root / "results" / f"{prefix}_full_{fold}.json"
        if path.exists():
            summary = json.loads(path.read_text())["summary"]
            assert summary["fold"] == fold and summary.get("limit", 0) == 0
            if "expected_tie_hit@1" not in summary and "uniform_tie_hit@1" in summary:
                summary["expected_tie_hit@1"] = summary["uniform_tie_hit@1"]
            records.append((label, summary))
    if not records:
        continue
    fig, ax = plt.subplots(figsize=(10, max(3, .63 * len(records) + 1.4)))
    y = np.arange(len(records))
    standard = [100 * r[1]["hit@1"] for r in records]
    adjusted = [100 * r[1]["expected_tie_hit@1"] for r in records]
    ax.barh(y + .16, standard, .3, color="#146b8c", label="Benchmark top-k rule")
    ax.barh(y - .16, adjusted, .3, color="#c17a27", label="Expected random-tie score")
    for pos, value in zip(y + .16, standard):
        ax.text(value + .15, pos, f"{value:.2f}%", va="center", fontsize=8)
    ax.set_yticks(y, [r[0] for r in records])
    ax.invert_yaxis()
    ax.set(xlabel="Hit@1 (%)", xlim=(0, max(standard) + 3),
           title=f"MassSpecGym formula-known retrieval — {'validation' if fold == 'val' else 'held-out test'}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="lower left", bbox_to_anchor=(.25, .04), fontsize=8, ncol=2)
    fig.text(.99, .01, "Different model recipes; these bars do not isolate recurrence. Full candidate sets.",
             ha="right", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(figures / f"{fold}_results.png", dpi=180)
    fig.savefig(figures / f"{fold}_results.pdf")
    plt.close(fig)
print(json.dumps({"figures": [str(p) for p in figures.glob("*_results.png")]}))
