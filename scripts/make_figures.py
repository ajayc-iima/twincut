"""Paper figures from results/tables.json, results/controls.json and reference/ablations.json -> paper/figures/."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths  # noqa: E402

BLUE, ORANGE, GREY, LIGHT, INK, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#c9c8c2", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False})


def save(fig, name):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(paths.FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#f1f0ec", ec=INK2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.8, shrinkA=0, shrinkB=0))


def fig_method():
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 11.2), ax.set_ylim(0, 3.4), ax.axis("off")
    box(ax, 0.0, 1.0, 1.9, 1.4, "Query spectrum\n(precursor m/z,\nion type)\n+ candidate list\n(same formula, ≤256)",
        fc="#ffffff")
    box(ax, 2.4, 2.2, 3.1, 1.05, "Inverse expert (MIST)\nfingerprint posterior →\nbalanced and whitened similarity",
        fc="#e3edfa", ec=BLUE)
    box(ax, 2.4, 0.15, 3.1, 1.05, "Forward expert (GNN)\nper-bond cleavage rates →\nfragment log-likelihood",
        fc="#fde9e0", ec=ORANGE)
    arrow(ax, (1.9, 2.0), (2.4, 2.7)), arrow(ax, (1.9, 1.4), (2.4, 0.7))
    box(ax, 6.0, 1.2, 1.9, 1.0, "Stage 1\nall candidates,\nsingle-bond cuts\n6 weights")
    box(ax, 8.4, 1.2, 1.9, 1.0, "Stage 2\ntop 32,\n+ two-bond cuts\n6 weights")
    arrow(ax, (5.5, 2.7), (6.0, 2.0)), arrow(ax, (5.5, 0.7), (6.0, 1.4))
    arrow(ax, (7.9, 1.7), (8.4, 1.7)), arrow(ax, (10.3, 1.7), (10.75, 1.7))
    ax.text(10.8, 1.7, "ranked\nlist", ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")
    ax.text(8.15, 1.0, "one weight vector per ion type;\nlistwise softmax fitted on validation", ha="center", va="top",
            fontsize=6.5, color=INK2)
    save(fig, "fig1_method")


def fig_accuracy(t):
    sets = [("Validation\n(out of fold)", t["validation"]), ("MassBank\n(external)", t["external"]["massbank"]),
            ("GNPS\n(external)", t["external"]["gnps"]),
            ("GNPS, fresh set\n(pre-registered)", t["external"]["gnps_fresh"])]
    systems = [("MIST cosine (published scoring)", "MIST cosine", LIGHT),
               ("MIST seven-transform head (14 weights)", "MIST 7-transform head", GREY),
               ("20-channel stack (40 weights)", "40-weight stack", INK2),
               ("Two-expert cascade (12 weights)", "Two-expert cascade (12)", BLUE)]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    for ax, (title, block) in zip(axes, sets):
        xs = []
        for key, label, color in systems:
            if key not in block["systems"]:
                continue
            i = len(xs)
            r = block["systems"][key]
            y = 100 * r["top1"]
            lo, hi = (100 * v for v in r["top1_ci"])
            ax.bar(i, y, width=.62, color=color, edgecolor="white", linewidth=1)
            ax.errorbar(i, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=INK, elinewidth=.7, capsize=2)
            ax.text(i, hi + 1.2, f"{y:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
            xs.append((i, label))
        ax.set_xticks([i for i, _ in xs], [l for _, l in xs], rotation=35, ha="right", fontsize=6.5)
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="y", color="#e6e5e0", lw=.5)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 65)
    axes[0].set_ylabel("Hit@1 (%), 95% molecule-bootstrap CI")
    save(fig, "fig2_accuracy")


def fig_contrasts(t):
    v, mb, gn, po = t["validation"], t["external"]["massbank"], t["external"]["gnps"], t["pooled"]
    fr = t["external"]["gnps_fresh"]
    key = "Two-expert cascade (12 weights) - 20-channel stack (40 weights)"
    rows = [("Validation", v["contrasts"]["cascade - stack"]), ("MassBank", mb["contrasts"]["cascade - stack"]),
            ("GNPS", gn["contrasts"]["cascade - stack"]), ("MassBank + GNPS", po[key]),
            ("GNPS fresh set\n(pre-registered)", fr["contrasts"]["cascade - stack"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, (field, cfield, title) in zip(axes, (("diff", "ci", "Per spectrum"), ("diff_macro", "ci_macro", "Per molecule"))):
        for i, (name, c) in enumerate(rows[::-1]):
            d, (lo, hi) = 100 * c[field], (100 * x for x in c[cfield])
            ax.plot([lo, hi], [i, i], color=BLUE, lw=1.6, solid_capstyle="round")
            ax.plot(d, i, "o", color=BLUE, ms=5, mec="white", mew=1)
            ax.text(hi + .25, i, f"{d:+.2f}", va="center", fontsize=6.5, color=INK)
        ax.axvline(0, color=INK2, lw=.6)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
        ax.set_title(f"{title}: cascade (12) − stack (40), points", fontsize=8, color=INK)
        ax.set_xlim(-2.5, 5.5)
        ax.grid(axis="x", color="#e6e5e0", lw=.5)
        ax.set_axisbelow(True)
    save(fig, "fig3_vs_stack")


def fig_controls(c):
    arms = c["swap"]["arms"]
    order = [("matched", "Matched spectrum"), ("MIST only", "MIST reads donor"),
             ("forward expert only", "Forward model reads donor"), ("both experts read the donor spectrum", "Both read donor")]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for i, (k, label) in enumerate(order):
        y = 100 * arms[k]["top1"]
        ax.barh(i, y, height=.6, color=BLUE if k == "matched" else GREY, edgecolor="white")
        ax.text(y + .8, i, f"{y:.1f}", va="center", fontsize=6.5, color=INK)
    chance = 100 * c["swap"]["chance_within_shortlist"]
    ax.axvline(chance, color=ORANGE, lw=1, ls=(0, (3, 2)))
    ax.text(chance + .6, -.5, f"chance {chance:.1f}", color=INK2, fontsize=6.5)
    ax.set_yticks(range(len(order)), [l for _, l in order])
    ax.invert_yaxis()
    ax.set_xlabel("Validation Hit@1 (%), fixed shortlist")
    ax.set_xlim(0, 60)
    save(fig, "fig4_spectrum_swap")


def fig_ablation(a):
    m = a["attention_model"]
    rows = [("Single-bond forward model", m["single_bond_forward"], GREY),
            ("Attention, single-bond tokens only", m["attention_without_two_bond"], GREY),
            ("Two-bond cuts, no attention", m["two_bond_no_attention"], BLUE),
            ("Attention + two-bond, fixed kernel", m["attention_fixed_kernel"], GREY),
            ("Attention + two-bond, learned kernel", m["attention_full"], GREY)]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for i, (label, v, color) in enumerate(rows):
        ax.barh(i, 100 * v, height=.6, color=color, edgecolor="white")
        ax.text(100 * v + .5, i, f"{100 * v:.1f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_xlabel("Hit@1 (%), each model alone on a top-32 shortlist")
    save(fig, "fig5_forward_ablation")


def fig_selective(s):
    names = [("massbank", "MassBank", INK2, "--"),
             ("gnps", "GNPS", BLUE, "-"), ("gnps_fresh", "GNPS fresh set", ORANGE, "-")]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for key, label, color, ls in names:
        r = s[key]["accuracy_at_coverage"]
        xs = sorted(r, key=float)
        ax.plot([100 * float(x) for x in xs], [100 * r[x] for x in xs], ls, color=color, lw=1.6, label=label)
    ax.set_xlabel("Coverage: most confident share of spectra (%)")
    ax.set_ylabel("Hit@1 among them (%)")
    ax.set_xlim(0, 100), ax.set_ylim(30, 100)
    ax.grid(color="#e6e5e0", lw=.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="lower left")
    save(fig, "fig6_selective")


def fig_scaling(r):
    fr = sorted(r, key=float)
    x = [r[f]["training_molecules"] for f in fr]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for key, label, color in (("stage1_oof", "Stage 1 with MIST (6 weights)", BLUE),
                              ("forward_alone", "Forward model alone", GREY)):
        y = [100 * r[f][key] for f in fr]
        ax.plot(x, y, "o-", color=color, lw=1.6, ms=5, mec="white", mew=1, label=label)
        ax.text(x[-1] * 1.08, y[-1], f"{y[-1]:.1f}", va="center", fontsize=6.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.minorticks_off()
    ax.set_xlim(x[0] / 1.4, x[-1] * 1.6)
    ax.set_xlabel("Training molecules (single-bond forward model)")
    ax.set_ylabel("Validation Hit@1 (%)")
    ax.grid(color="#e6e5e0", lw=.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="center right")
    save(fig, "fig7_scaling")


if __name__ == "__main__":
    t = json.loads((paths.RESULTS / "tables.json").read_text())
    c = json.loads((paths.RESULTS / "controls.json").read_text())
    a = json.loads((paths.REFERENCE / "ablations.json").read_text())
    fig_method()
    fig_accuracy(t)
    fig_contrasts(t)
    fig_controls(c)
    fig_ablation(a)
    if (paths.RESULTS / "selective.json").exists():
        fig_selective(json.loads((paths.RESULTS / "selective.json").read_text()))
    if (paths.RESULTS / "scaling.json").exists():
        fig_scaling(json.loads((paths.RESULTS / "scaling.json").read_text()))
    print("figures written to", paths.FIGURES)
