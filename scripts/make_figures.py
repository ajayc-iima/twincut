"""Build the paper's vector figures from the frozen evaluations and validation experiments."""
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as DrawingPath
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import paths

INK, MUTED, GRID = "#1a2f3b", "#495e69", "#dce4e6"
BLUE, TEAL, ORANGE = "#205680", "#076e6a", "#a34824"
PALE, PEACH = "#e8f2f4", "#f9eee6"
FADE, HALO = "#b3bec4", "#f3d5c3"
UNMATCHED, PALE_BLUE, PALE_ORANGE = "#89969c", "#a9c1d6", "#e2b9a5"
COHORTS = ("Validation", "MassBank", "GNPS", "Fresh GNPS")
EXTERNAL = (("massbank", "MassBank", MUTED, "s"), ("gnps", "GNPS", ORANGE, "^"),
            ("gnps_fresh", "Fresh GNPS", TEAL, "o"))
W = 7.05
FROZEN, TRAIN, FIXED = "#2f5f8f", "#a34824", "#5d7079"
EQUATION, CARD = "#334b57", "#eef6f6"
TIGHT = 2  # a mass match counts as close when it lies within this many sigma of the measured peak
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": .65,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 7.8, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def read(name, folder=paths.RESULTS):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf8"))


def save(fig, name):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths.FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontweight="bold", fontsize=10.5, va="top")
    fig.text(x + .032, y, title, fontweight="bold", fontsize=9.0, va="top")


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=.65)
    ax.set_axisbelow(True)


def key(label, color, marker="o", line="-", fill=None):
    return Line2D([], [], label=label, color=color, marker=marker, linestyle=line, ms=4.4, lw=1.2,
                  mfc=color if fill is None else fill)


def minus(text):
    return text.replace("-", "−")


def subscripts(formula):
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def molecule(ax, drawing, keep=None, cuts=(), bonds=(), halo=HALO, halo_lw=11,
             cut_w=2.6, cut_mask=5.5):
    """Draw RDKit's bonds, stereochemistry and atom glyphs as native vector paths.

    With `keep`, the retained piece stays dark on a halo, the other atoms fade and each cut bond is crossed."""
    codes = {"moveTo": DrawingPath.MOVETO, "lineTo": DrawingPath.LINETO,
             "qCurveTo": DrawingPath.CURVE3, "curveTo": DrawingPath.CURVE4}
    art = ElementTree.fromstring(drawing["svg"])
    _, _, width, height = map(float, art.attrib["viewBox"].split())
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.axis("off")
    scale = min(ax.bbox.width/width, ax.bbox.height/height) * 72 / ax.figure.dpi
    xy = np.array(drawing["atom_xy"])
    if keep is not None:
        keep = set(keep)
        for u, v in bonds:
            if u in keep and v in keep:
                ax.plot(*xy[[u, v]].T, color=halo, lw=scale*halo_lw, solid_capstyle="round", zorder=0)
    for element in art.findall("{http://www.w3.org/2000/svg}path"):
        pen = RecordingPen()
        parse_path(element.attrib["d"], pen)
        points, steps = [], []
        for op, args in pen.value:
            if op == "closePath":
                points.append((0, 0))
                steps.append(DrawingPath.CLOSEPOLY)
            elif op != "endPath":
                points.extend(args)
                steps.extend([codes[op]]*len(args))
        atoms = {int(part[5:]) for part in element.get("class", "").split() if part.startswith("atom-")}
        if not atoms:  # RDKit closes each bond corner with an unlabelled stroke
            atoms = {int(np.linalg.norm(xy - np.mean(points, axis=0), axis=1).argmin())}
        tone = FADE if keep is not None and not atoms <= keep else INK
        style = dict(part.split(":", 1) for part in element.get("style", "").split(";") if ":" in part)
        face = style.get("fill", element.get("fill", "none"))
        ax.add_patch(PathPatch(DrawingPath(points, steps), facecolor="none" if face == "none" else tone,
                               edgecolor="none" if style.get("stroke", "none") == "none" else tone,
                               lw=scale*float(style.get("stroke-width", "1").removesuffix("px")),
                               capstyle="round", joinstyle="round", zorder=2))
    for retained, lost in cuts:
        middle, along = xy[[retained, lost]].mean(axis=0), xy[lost] - xy[retained]
        across = np.stack([middle - .36*along[::-1]*[-1, 1], middle + .36*along[::-1]*[-1, 1]])
        ax.plot(*across.T, color="white", lw=scale*cut_mask, solid_capstyle="butt", zorder=3)
        ax.plot(*across.T, color=ORANGE, lw=scale*cut_w, ls=(0, (1.6, 1)), zorder=4)


def method(case):
    height = 4.20
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(.45, 4.65))
    ax.axis("off")
    target = case["candidates"]["target"]

    def t(x, y, s, size=6.6, color=INK, weight="normal", ha="left", va="top",
          style="normal", rot=0, ls=1.12):
        ax.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va,
                style=style, rotation=rot, linespacing=ls, zorder=6)

    def arrow(x1, y1, x2, y2, color=INK, lw=.85, ms=6.5):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    shrinkA=0, shrinkB=0, mutation_scale=ms))

    def line(xs, ys, color=INK, lw=.85):
        ax.plot(xs, ys, color=color, lw=lw, zorder=3, solid_capstyle="butt",
                solid_joinstyle="miter")

    def inset(x, y, w, h):
        return fig.add_axes([x/W, (y-.45)/height, w/W, h/height])

    def rule(x, y0, y1, color):
        ax.plot([x, x], [y0, y1], color=color, lw=2.0, alpha=.55,
                solid_capstyle="butt", zorder=2)

    def dot(x, y):
        ax.add_patch(Circle((x, y), .022, fc=INK, ec="none", zorder=5))

    def sigma(x, y, color=INK):
        ax.add_patch(Circle((x, y), .145, fc="white", ec=color, lw=.85, zorder=3))
        t(x, y, r"$\Sigma$", 7.6, color, "bold", ha="center", va="center")

    def fingerprint(x, y, color, rows=4, cols=9, seed=3):
        rng = np.random.default_rng(seed)
        on = rng.random((rows, cols)) > .52
        s = .031
        for r in range(rows):
            for c in range(cols):
                ax.add_patch(Rectangle((x+c*s*1.22, y+(rows-1-r)*s*1.22), s, s,
                                       fc=color if on[r, c] else "white",
                                       ec=color, lw=.28, alpha=1 if on[r, c] else .45,
                                       zorder=3))

    def graph_glyph(x, y, color, two=False):
        pts = np.array([[0, .5], [.35, .95], [.75, .62], [.62, .12], [.18, .08]])
        edges = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2))
        for u, v in edges:
            kw = dict(color=color, lw=.8, zorder=3)
            if two and (u, v) == (4, 0):
                kw.update(ls=(0, (1.4, 1.1)))
            ax.plot(x+pts[[u, v], 0]*.42, y+pts[[u, v], 1]*.22, **kw)
        for i, (px, py) in enumerate(pts):
            ax.add_patch(Circle((x+px*.42, y+py*.22), .022,
                                fc="white" if i != 2 else color, ec=color, lw=.7, zorder=4))

    def gaussian_glyph(x, y, color, width=.34, height=.17):
        g = np.linspace(-4, 4, 120)
        ax.plot(x + (g+4)/8*width, y + np.exp(-.5*g**2)*height, color=color, lw=.9, zorder=3)
        ax.plot([x, x+width], [y, y], color=color, lw=.5, alpha=.6, zorder=2)

    # ================================================================ heading
    t(.04, 4.55, "A", 11, weight="bold")
    t(.21, 4.555, "TwinCut inference", 9.7, weight="bold")
    t(1.76, 4.558, "two experts, two listwise stages", 6.7, MUTED, style="italic")

    for x, fc, ec, label in ((5.80, "#dce8f5", FROZEN, "frozen"),
                             (6.35, "#fbe4d4", TRAIN, "trained")):
        ax.add_patch(Rectangle((x, 4.495), .075, .075, fc=fc, ec=ec, lw=.55, zorder=3))
        t(x+.105, 4.533, label, 5.0, MUTED, va="center")

    # ================================================================ query
    t(.05, 4.26, "query", 7.0, weight="bold")
    spec = inset(.05, 3.63, .92, .48)
    mz, intensity = np.array(case["peaks"]).T
    spec.vlines(mz, 0, intensity, color=INK, lw=.75)
    spec.set(xlim=(30, 172), ylim=(0, 1.06), yticks=[])
    spec.set_xticks([50, 100, 150])
    spec.tick_params(axis="x", labelsize=4.7, length=2, pad=1.1)
    for side in ("top", "right", "left"):
        spec.spines[side].set_visible(False)

    t(.05, 3.47, r"[M+H]$^{+}$ 230.0924", 5.7, MUTED)
    t(.05, 3.38, "candidate list $\\cdot$ same formula", 5.4, MUTED)
    t(.05, 3.30, "$N$ $\\leq$ 256", 5.3, MUTED)

    # candidate stack (list motif, not a module box)
    ax.add_patch(FancyBboxPatch((.105, 2.62), .80, .53,
                                boxstyle="round,pad=0,rounding_size=.035",
                                fc="white", ec=GRID, lw=.55, zorder=2))
    ax.add_patch(FancyBboxPatch((.06, 2.56), .80, .53,
                                boxstyle="round,pad=0,rounding_size=.035",
                                fc="white", ec=GRID, lw=.55, zorder=3))
    molecule(inset(.075, 2.58, .77, .50), target["small"])

    # ================================================================ experts
    # MIST
    rule(1.28, 3.62, 4.16, FROZEN)
    t(1.37, 4.12, "MIST", 6.8, weight="bold")
    t(1.37, 4.02, "frozen", 5.4, MUTED)
    t(1.37, 3.93, "4096 bits", 5.4, MUTED)
    fingerprint(1.37, 3.64, FROZEN)
    arrow(.985, 3.86, 1.255, 3.86)

    # list similarity
    rule(2.18, 3.62, 4.16, FIXED)
    t(2.27, 4.12, "list similarity", 6.8, weight="bold")
    t(2.27, 4.00, r"$s^{\mathrm{bal}}, s^{\mathrm{wh}}\in\mathbb{R}^{N}$", 5.9, EQUATION)
    t(2.27, 3.87, "vs. all $N$ candidates", 5.3, MUTED, style="italic")
    arrow(1.735, 3.715, 2.155, 3.715)

    # forward GNN
    rule(1.28, 2.72, 3.36, TRAIN)
    t(1.37, 3.32, "forward GNN", 6.7, weight="bold")
    t(1.37, 3.21, "single cuts $\\cdot$ 3 seeds", 5.4, MUTED)
    t(1.37, 3.11, "peaks + $N$ graphs", 5.3, MUTED)
    graph_glyph(1.37, 2.79, TRAIN)
    t(1.78, 2.965, r"$s_1\in\mathbb{R}^{N}$", 5.7, EQUATION)
    t(1.78, 2.855, "peak likelihood", 5.3, MUTED)
    arrow(.91, 3.02, 1.255, 3.02)

    # ================================================================ stage 1
    sigma(3.55, 3.55)
    t(3.77, 3.60, "stage 1 $\\cdot$ 6 weights", 5.6, MUTED)
    t(3.77, 3.50, "softmax over $N$", 5.3, MUTED)

    # similarity output bus: into stage 1, branch up and across to stage 2
    line([3.04, 3.55], [3.87, 3.87])
    dot(3.55, 3.87)
    line([3.55, 3.55], [3.87, 4.22])
    line([3.55, 3.55], [3.695, 3.87])
    arrow(3.55, 3.79, 3.55, 3.695)
    line([3.55, 5.28], [4.22, 4.22])
    line([5.28, 5.28], [4.22, 3.79])
    arrow(5.28, 3.79, 5.28, 3.695)
    t(4.28, 4.265, "same two similarities, re-standardised within $K$", 5.2,
      MUTED, ha="center", va="bottom", style="italic")

    # s1 into stage 1 from the left
    line([2.37, 3.14], [2.965, 2.965])
    line([3.14, 3.14], [2.965, 3.55])
    arrow(3.14, 3.55, 3.405, 3.55)

    # stage 1 -> expanded GNN
    line([3.55, 3.55], [3.405, 3.18])
    line([3.55, 3.90], [3.18, 3.18])
    arrow(3.90, 3.18, 4.065, 3.18)
    t(3.69, 3.30, "top 32", 5.2, ORANGE, "bold")

    # ================================================================ expanded GNN
    rule(4.08, 2.72, 3.36, TRAIN)
    t(4.17, 3.32, "expanded GNN", 6.7, weight="bold")
    t(4.17, 3.21, "single + two cuts", 5.4, MUTED)
    t(4.17, 3.11, "peaks + $K$ graphs", 5.3, MUTED)
    graph_glyph(4.17, 2.79, TRAIN, two=True)
    t(4.63, 2.965, r"$s_2\in\mathbb{R}^{K}$", 5.7, EQUATION)
    t(4.63, 2.855, "peak likelihood", 5.3, MUTED)

    # ================================================================ stage 2
    sigma(5.28, 3.55)
    t(5.02, 3.82, "stage 2 $\\cdot$ 6 weights", 5.6, MUTED, ha="right")
    t(5.02, 3.72, "softmax over $K$", 5.3, MUTED, ha="right")

    # s2 into stage 2
    line([5.09, 5.28], [2.965, 2.965])
    line([5.28, 5.28], [2.965, 3.32])
    arrow(5.28, 3.32, 5.28, 3.405)

    # stage 2 -> ranked list
    arrow(5.425, 3.55, 5.735, 3.55)

    # ================================================================ ranked list
    t(5.76, 4.26, "ranked list", 7.0, weight="bold")
    ax.add_patch(FancyBboxPatch((5.74, 2.64), 1.28, 1.50,
                                boxstyle="round,pad=0,rounding_size=.045",
                                fc=CARD, ec="none", zorder=1))
    ax.add_patch(Circle((5.93, 3.93), .105, fc=BLUE, ec="none", zorder=3))
    t(5.93, 3.93, "1", 6.4, "white", "bold", ha="center", va="center")
    ax.add_patch(Circle((6.81, 3.93), .068, fc=TEAL, ec="none", zorder=3))
    ax.plot([6.782, 6.806, 6.845], [3.928, 3.905, 3.956], color="white",
            lw=1.0, solid_capstyle="round", solid_joinstyle="round", zorder=4)

    molecule(inset(5.84, 3.23, 1.06, .53), target["small"])
    t(6.38, 3.14, "correct", 6.5, TEAL, "bold", ha="center")
    t(6.38, 3.03, r"C$_{12}$H$_{11}$N$_3$O$_2$", 5.3, MUTED, ha="center")
    ax.plot([5.82, 6.94], [2.94, 2.94], color=GRID, lw=.55, zorder=2)
    t(6.38, 2.85, "Hit@1 = 1", 5.8, INK, "bold", ha="center")
    t(6.38, 2.74, "top-1 of 256", 5.0, MUTED, ha="center")

    # ================================================================ panel B
    ax.plot([.04, 7.01], [2.34, 2.34], color=GRID, lw=.7)
    t(.04, 2.245, "B", 10.5, weight="bold")
    t(.21, 2.25, "from a cut to a candidate score", 9.0, weight="bold")


    examples = target["examples"]
    cuts = (("single", "single cut", "one acyclic bond", r"$h\in\{-1,0,+1\}$"),
            ("bridge", "two bridge single bonds", "the piece between them", r"$h\in\{-2,0,+2\}$"),
            ("ring", "two ring bonds", "either piece is kept", r"$h\in\{-2,0,+2\}$"))
    for x, (name, title, note, hnote) in zip((.05, 1.48, 2.91), cuts):
        t(x+.01, 2.08, title, 6.7, weight="bold")
        molecule(inset(x, 1.04, 1.34, .92), target["small"],
                 examples[name]["atoms"], examples[name]["cut_bonds"],
                 target["bonds"], halo="#eec0a6", halo_lw=13, cut_w=3.2,
                 cut_mask=6.6)
        t(x+.01, .95, note, 5.5, MUTED)
        t(x+.01, .85, hnote, 5.7, EQUATION)
    t(.05, .70, "halo = retained piece  $\\cdot$  dashed = cut bond", 5.0,
      MUTED, style="italic")

    arrow(4.27, 1.50, 4.43, 1.50, ms=6)

    # peak model
    t(4.46, 2.08, "one peak, all hypotheses", 6.0, weight="bold")
    win = inset(4.46, 1.32, 2.16, .62)
    grid = np.linspace(-8, 8, 500)
    means, heights = (-2.5, -.3, 2.1), (.45, 1.0, .52)
    peaks = [h*np.exp(-.5*((grid-m)/.72)**2) for m, h in zip(means, heights)]
    mix = sum(peaks)
    mix = mix/mix.max()
    win.axvspan(-5, 5, color=PEACH, lw=0, zorder=0)
    for peak in peaks:
        win.plot(grid, peak/1.18, color="#d3a992", lw=.55, zorder=2)
    win.plot(grid, mix, color=ORANGE, lw=1.0, zorder=3)
    win.vlines(0, 0, 1.04, color=INK, lw=1.0, zorder=4)
    win.text(.25, 1.02, "$m_j$", size=5.0, ha="left", va="bottom")
    win.text(-4.75, 1.05, r"$\pm5\sigma$", size=4.7, color=MUTED, va="bottom")
    win.set(xlim=(-8, 8), ylim=(0, 1.20), xticks=[], yticks=[])
    for side in ("top", "right", "left"):
        win.spines[side].set_visible(False)
    win.set_xlabel(r"mass error ($\sigma$)", fontsize=4.7, labelpad=.8)

    t(4.46, 1.15, r"$R_j=\sum_a \pi_a\,W\,\mathcal{N}(m_j\mid\mu_a,\sigma_j^2)$",
      6.1, EQUATION)
    t(4.46, .95, r"$\ell_j=\beta_c+(1-\beta_c)\,R_j$", 6.1, EQUATION)
    t(4.46, .75, r"$s=\sum_j w_j\log\ell_j$,   $w_j=\sqrt{I_j}\,/\,\sum_k\sqrt{I_k}$",
      6.1, EQUATION)
    t(4.46, .59, "candidates ranked by $s$", 5.2, MUTED, style="italic")

    save(fig, "fig1_method")


def accuracy(t):
    fig = plt.figure(figsize=(W, 2.55))
    blocks = [t["validation"], *(t["external"][k] for k, *_ in EXTERNAL)]
    model = "Two-expert cascade (12 weights)"
    methods = [("MIST cosine (published scoring)", "MIST cosine", MUTED, "s"),
               ("40-weight ensemble", "Ensemble", ORANGE, "^"), (model, "TwinCut", BLUE, "o")]
    a = fig.add_axes([.145, .255, .337, .625])
    b = fig.add_axes([.545, .255, .425, .625])
    heading(fig, .012, .985, "A", "First-ranked structures")
    heading(fig, .513, .985, "B", "Where the reference finished")
    pos = np.arange(4)[::-1]
    for (name, label, color, marker), off in zip(methods, [.205, 0, -.205]):
        for i, block in enumerate(blocks):
            s = block["systems"][name]
            lo, hi = np.array(s["top1_ci"]) * 100
            y = pos[i] + off
            a.hlines(y, lo, hi, color=color, lw=1.0)
            a.plot(100 * s["top1"], y, marker, ms=4.1, color=color)
    hit = 100 * np.array([block["systems"][model]["top1"] for block in blocks])
    reach = 100 * np.array([block["shortlist_recall"] for block in blocks])
    left = np.zeros(4)
    palette = [BLUE, "#90b3c3", "#e4e9e9"]
    for width, color, fg in zip((hit, reach-hit, 100-reach), palette, ("white", INK, INK)):
        b.barh(pos, width, left=left, height=.56, color=color, edgecolor="white", lw=.6)
        for x, extent, y in zip(left, width, pos):
            b.text(x + extent/2, y, f"{extent:.1f}", ha="center", va="center", fontsize=7.6, color=fg)
        left += width
    a.set(yticks=pos, yticklabels=COHORTS, xlim=(24, 58), xticks=[25, 35, 45, 55], xlabel="Hit@1 per spectrum (%)")
    b.set(yticks=[], xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Share of spectra (%)")
    for ax in (a, b):
        ax.set_ylim(-.53, 3.53)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        grid(ax, "x")
    fig.legend(handles=[key(n, c, m, "") for _, n, c, m in methods], loc="lower left",
               bbox_to_anchor=(.007, -.016), ncol=3, columnspacing=.9, handletextpad=.25)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in zip(
        palette, ("Rank 1", "Other finalist", "Outside shortlist"))], loc="lower left",
        bbox_to_anchor=(.506, -.016), ncol=3, columnspacing=.8, handlelength=1, handletextpad=.35)
    save(fig, "fig2_accuracy")


def contrasts(t, fresh):
    fig = plt.figure(figsize=(W, 2.62))
    a = fig.add_axes([.234, .185, .40, .665])
    rows = [t["validation"]["contrasts"]["cascade - ensemble"]]
    rows.extend(t["external"][k]["contrasts"]["cascade - ensemble"] for k in ("massbank", "gnps"))
    rows.extend([t["pooled"]["Two-expert cascade (12 weights) - 40-weight ensemble"],
                 fresh["hypotheses"]["H1 (primary)"]])
    labels = ["Validation", "MassBank", "GNPS", "MassBank + GNPS", "Fresh GNPS\n(confirmatory)"]
    a.axvline(0, color=INK, lw=.9)
    a.axhspan(-.50, .49, color=PALE, zorder=-1)
    # the first external protocol required the per-spectrum lower bound to stay above -1 on both cohorts
    a.plot([-1, -1], [1.5, 3.5], color=MUTED, lw=.9, ls=(0, (1, 1.6)))
    a.text(-1, 3.50, "−1 margin", size=6.6, color=MUTED, ha="center", va="bottom")
    fig.text(.012, .985, "Paired change in Hit@1 from the 40-weight ensemble to TwinCut",
             size=9.2, weight="bold", va="top")
    cols = [.752, .917]
    styles = [(MUTED, "s", "white"), (BLUE, "o", BLUE)]
    for x, name, (color, marker, fill) in zip(cols, ["Per spectrum", "Per molecule"], styles):
        fig.text(x+.012, .878, name, color=color, weight="bold", ha="center", fontsize=7.9)
        fig.add_artist(Line2D([x-.062], [.892], marker=marker, color=color, mfc=fill, ms=4.5,
                              transform=fig.transFigure))
    for i, row in enumerate(rows):
        y = 4 - i
        spec = row if i != 4 else row["per_spectrum"]
        for j, (d, ci) in enumerate(((spec["diff"], spec["ci"]), (row["diff_macro"], row["ci_macro"]))):
            value = d * 100
            lo, hi = np.array(ci) * 100
            cy = y + (.15 if j == 0 else -.15)
            color, marker, fill = styles[j]
            a.hlines(cy, lo, hi, color=color, lw=1.1)
            a.plot(value, cy, marker, color=color, ms=4.5, mfc=fill)
            fy = .185 + .665 * (y + .56) / 5.12
            fig.text(cols[j], fy, minus(f"{value:+.2f} [{lo:.2f}, {hi:.2f}]"),
                     ha="center", va="center", fontsize=7.0,
                     weight="bold" if (i == 4 and j == 1) else "normal")
    a.set(yticks=range(5), yticklabels=labels[::-1], ylim=(-.56, 4.56), xlim=(-2.25, 5.1),
          xticks=[-2, 0, 2, 4], xlabel="Difference (percentage points)")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    grid(a, "x")
    save(fig, "fig3_vs_stack")


def controls(val, test, fixed):
    fig = plt.figure(figsize=(W, 2.72))
    va, te = val["swap"]["arms"], test["arms"]
    blocks = [(va, ["matched", "forward expert only", "MIST only", "both experts read the donor spectrum"], "validation"),
              (te, ["matched", "swap_forward_only", "swap_mist_only", "swap_both"], "test")]
    cmap = LinearSegmentedColormap.from_list("hits", ["#f2f5f2", "#b2cfce", "#5894a5", "#174b70"])
    norm = Normalize(0, 60)
    for i, (block, keys, cohort) in enumerate(blocks):
        x = [.135, .615][i]
        ax = fig.add_axes([x, .33, .355, .535])
        heading(fig, [.012, .513][i], .985, "AB"[i], ["Validation", "MassSpecGym test"][i])
        values = np.array([100 * block[k]["top1"] for k in keys]).reshape(2, 2)
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        for (y, j), value in np.ndenumerate(values):
            ax.text(j, y, f"{value:.2f}%", color="white" if value >= 35 else INK,
                    ha="center", va="center", fontsize=11, weight="bold")
        ax.axhline(.5, color="white", lw=1.8)
        ax.axvline(.5, color="white", lw=1.8)
        ax.set(xticks=[0, 1], xticklabels=["Matched", "Donor"], yticks=[0, 1], yticklabels=["Matched", "Donor"],
               xlabel="Forward model input", ylabel="MIST input")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(x+.1775, .096, f"Same shortlists · uninformative input {100*fixed[cohort]:.2f}%",
                 ha="center", size=6.9, color=MUTED)
        fig.text(x+.1775, .052, f"Random ordering {100*fixed[cohort+'_chance']:.2f}%",
                 ha="center", size=6.9, color=MUTED)
    save(fig, "fig4_spectrum_swap")


def selective(s):
    fig = plt.figure(figsize=(W, 2.86))
    a = fig.add_axes([.094, .275, .366, .585])
    b = fig.add_axes([.607, .275, .362, .585])
    heading(fig, .012, .988, "A", "Accuracy at a given coverage")
    heading(fig, .52, .988, "B", "Confidence calibration")
    b.plot([0, 100], [0, 100], lw=.9, color=MUTED, ls=(0, (3, 3)))
    fills = {"massbank": "white", "gnps": "white", "gnps_fresh": TEAL}
    for dataset, name, color, marker in EXTERNAL:
        r = s[dataset]
        items = sorted(r["accuracy_at_coverage"].items(), key=lambda it: float(it[0]))
        a.plot([float(k)*100 for k, _ in items], [v*100 for _, v in items], color=color,
               marker=marker, ms=3.7, lw=1.0, mfc=fills[dataset])
        bins = r["reliability"]
        b.plot([v["mean_confidence"]*100 for v in bins], [v["hit1"]*100 for v in bins],
               color=color, marker=marker, ms=4.6, lw=1, mfc=fills[dataset])
    a.set(xlim=(0, 103), ylim=(35, 102), xticks=[0, 25, 50, 75, 100], yticks=[40, 60, 80, 100],
          xlabel="Coverage (% of spectra retained)", ylabel="Hit@1 among retained (%)")
    b.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100],
          xlabel="Mean confidence in bin (%)", ylabel="Observed Hit@1 in bin (%)")
    for ax in (a, b):
        grid(ax, "both")
    handles = [key(label, c, m, fill=fills[d]) for d, label, c, m in EXTERNAL]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (3, 3)), lw=1, label="Perfect calibration"))
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.008))
    save(fig, "fig6_selective")


def scaling(s, contrasts):
    series = dict(forward_alone="forward", rate_table_only_alone="table", stage1_oof="forward_stage1",
                  rate_table_only_stage1="table_stage1")
    fractions = sorted(s, key=float)
    r = [s[k] for k in sorted(s, key=float)]
    fig = plt.figure(figsize=(W, 2.66))
    x = np.arange(4)
    for j, (fit, base, ylimits, ticks) in enumerate((
            ("forward_alone", "rate_table_only_alone", (23.4, 31.9), [24, 26, 28, 30]),
            ("stage1_oof", "rate_table_only_stage1", (46.25, 50.35), [47, 48, 49, 50]))):
        ax = fig.add_axes([[.097, .583][j], .265, .38, .595])
        heading(fig, [.012, .502][j], .988, "AB"[j], ["Forward model alone", "Fused with MIST at stage 1"][j])
        for field, color, marker in ((fit, BLUE, "o"), (base, ORANGE, "s")):
            y = [100 * v[field] for v in r]
            ax.plot(x, y, color=color, marker=marker, ls="-" if field == fit else "--", ms=4.3, lw=1.25,
                    mfc=color if field == fit else "white")
            edge = y[:1]                                 # paired interval of the change from the smallest fraction
            for i in (1, 2, 3):
                lo, hi = (y[0] + 100*v for v in contrasts[f"{series[field]}: {float(fractions[i]):g} - {float(fractions[0]):g}"]["ci"])
                ax.vlines(x[i], lo, hi, color=color, lw=1, zorder=1.5)
                edge.append(hi if field == fit else lo)
            for end in (0, 3):
                ax.annotate(f"{y[end]:.2f}", (x[end], edge[end]), xytext=(0, 6 if field == fit else -6),
                            textcoords="offset points", ha="center", va="bottom" if field == fit else "top",
                            size=6.8, color=color)
        ax.set(xlim=(-.3, 3.3), ylim=ylimits, yticks=ticks, xticks=x,
               xticklabels=[f"{v['training_molecules']:,}" for v in r], xlabel="Training molecules",
               ylabel="Validation Hit@1 (%)")
        ax.tick_params(axis="x", labelsize=7.3)
        grid(ax, "y")
    fig.legend(handles=[key("Learned cut rates", BLUE), key("Refitted rate table only", ORANGE, "s", "--", "white")],
               ncol=2, loc="lower center", bbox_to_anchor=(.5, -.02))
    save(fig, "fig7_scaling")


def ablation(m, t, seeds):
    fig = plt.figure(figsize=(W, 2.34))
    a = fig.add_axes([.227, .225, .26, .615])
    b = fig.add_axes([.655, .225, .313, .615])
    heading(fig, .012, .987, "A", "Forward-model ablations")
    heading(fig, .513, .987, "B", "Two-cut gain in the cascade")
    cases = [("Attention only", "attention_without_two_bond_minus_single"),
             ("Two cuts only", "two_bond_no_attention_minus_single"),
             ("Both changes", "attention_full_minus_single")]
    for y, (_, k) in zip([2, 1, 0], cases):
        d, ci = m[k]
        a.hlines(y, 100*ci[0], 100*ci[1], color=ORANGE, lw=1.35)
        a.plot(100*d, y, "o", color=ORANGE, ms=4.6)
        a.text(100*d, y+.2, minus(f"{100*d:+.2f}"), size=7.0, color=ORANGE, ha="center", va="bottom")
    a.set(yticks=[2, 1, 0], yticklabels=[n for n, _ in cases], ylim=(-.45, 2.6),
          xlim=(-1.25, 9.35), xticks=[0, 2, 4, 6, 8], xlabel="Δ Hit@1 (points)")
    vals = seeds["summary"]["val_two_bond_gain"]["values"]
    for y, (seed, d) in enumerate(reversed(list(sorted(vals.items())))):
        if seed == "1051":
            ci = t["validation"]["contrasts"]["cascade - single-bond stage 2"]["ci"]
            b.hlines(y, *(100*np.array(ci)), color=BLUE, lw=1.35)
        b.plot(100*d, y, "o" if seed == "1051" else "D", color=BLUE, mfc=BLUE if seed == "1051" else "white", ms=4.3)
        b.text(3.5, y, minus(f"{100*d:+.2f}"), size=7.0, color=BLUE, ha="left", va="center")
    b.set(yticks=range(5), yticklabels=[f"{s} (released)" if s == "1051" else s for s in sorted(vals, reverse=True)],
          ylim=(-.48, 4.48), xlim=(-.18, 4.05), xticks=[0, 1, 2, 3], xlabel="Δ Hit@1 (points)", ylabel="Training seed")
    for ax in (a, b):
        ax.axvline(0, color=MUTED, lw=.8)
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    save(fig, "fig5_forward_ablation")


def case(record):
    height = 5.42
    fig = plt.figure(figsize=(W, height))
    peaks = np.array(record["peaks"])
    cands = [record["candidates"][k] for k in ("target", "rival")]
    # label the peaks above m/z 100 that a piece of the reference matches closely
    shown = [p for p in cands[0]["pieces"] if abs(p["mass_error_sigma"]) <= TIGHT and p["mz"] > 100]
    letters = {p["peak"]: "abcdefgh"[i] for i, p in enumerate(shown)}
    kinds = {"single": "one cut", "bridge": "two bridge cuts", "ring": "two ring cuts"}
    for j, (cand, label) in enumerate(zip(cands, ("Reference structure", "Stage-1 winner"))):
        off = .493*j
        heading(fig, .012+off, .990, "AB"[j], label)
        molecule(fig.add_axes([.045+off, .775, .42, .185]), cand)
        a, _, b = cand["ranks"]
        fig.text(.253+off, .752, f"Stage 1 rank {a}   →   Final rank {b}", ha="center", size=8.4, weight="bold")
        spectrum = fig.add_axes([.087+off, .545, .365, .17])
        pieces = {p["peak"]: p for p in cand["pieces"]}
        for i, (mz, intensity) in enumerate(peaks):
            p = pieces.get(i)
            close = p is not None and abs(p["mass_error_sigma"]) <= TIGHT
            color = UNMATCHED if p is None else ((BLUE if close else PALE_BLUE) if p["cuts"] == 1 else
                                                 (ORANGE if close else PALE_ORANGE))
            spectrum.vlines(mz, 0, 100*intensity, color=color, lw=1.15)
            if i in letters:
                spectrum.text(mz, 100*intensity+3, letters[i], size=7.4, weight="bold", ha="center", va="bottom")
        spectrum.set(xlim=(37, 167), ylim=(0, 124), xticks=[40, 70, 100, 130, 160],
                     yticks=[0, 50, 100], xlabel="Product ion m/z")
        spectrum.tick_params(labelsize=7.3)
        if j == 0:
            spectrum.set_ylabel("Rel. intensity (%)")
        else:
            spectrum.tick_params(labelleft=False)
        grid(spectrum, "y")
        one, two = sum(cand["single_match"]), sum(cand["additional_two_cut_match"])
        near = sum(abs(p["mass_error_sigma"]) <= TIGHT for p in cand["pieces"])
        fig.text(.263+off, .455, f"Matches within 5σ: {one} single-cut, {two} two-cut · {near} pieces within {TIGHT}σ",
                 ha="center", size=7.1)
        fig.text(.03+off, .418, "Admissible pieces matching the labelled peaks", size=7.6, weight="bold", va="top")
        cells = [pieces[i] for i in letters if i in pieces and abs(pieces[i]["mass_error_sigma"]) <= TIGHT]
        for n, p in enumerate(cells):
            x, y = .03 + off + .232*(n % 2), .232 - .172*(n // 2)
            fig.text(x+.005, y+.146, f"{letters[p['peak']]}", size=8.0, weight="bold", va="top")
            fig.text(x+.03, y+.145, f"m/z {p['mz']:.4f}", size=7.0, va="top")
            molecule(fig.add_axes([x, y+.012, .222, .112]), cand["small"], p["atoms"], p["cut_bonds"], cand["bonds"])
            fig.text(x+.111, y+.012, minus(f"{kinds[p['route']]}, h = {p['shift']:+d}, {p['mass_error_mda']:+.2f} mDa")
                     .replace("+0,", "0,"), size=6.6, color=MUTED, ha="center", va="top")
        missing = [letter for i, letter in letters.items() if i not in pieces]
        if missing:
            fig.text(.263+off, .128, "No admissible piece within 5σ for peak" + ("s " if len(missing) > 1 else " ")
                     + " or ".join(missing), ha="center", size=7.1, color=MUTED, style="italic")
    handles = [Line2D([], [], color=c, label=n, lw=2.1) for c, n in (
        (UNMATCHED, "Unmatched"), (BLUE, "Single-cut match"), (ORANGE, "Additional two-cut match"),
        (PALE_ORANGE, f"Paler tint: {TIGHT}–5σ"))]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.012), columnspacing=1.2)
    save(fig, "fig8_validation_case")


if __name__ == "__main__":
    tables = read("tables")
    example = read("validation_case")
    method(example)
    accuracy(tables)
    contrasts(tables, read("fresh_gnps"))
    controls(read("controls"), read("test_fold_controls"), read("review2_checks")["uninformative_fixed_shortlist"])
    selective(read("selective"))
    scaling(read("review_checks")["scaling_refit_rate_table"], read("scaling_intervals")["contrasts"])
    ablation(read("ablations", paths.REFERENCE)["attention_model"], tables, read("seed_robustness"))
    case(example)
    print(f"Wrote eight vector figures and their PNG previews to {paths.FIGURES}")
