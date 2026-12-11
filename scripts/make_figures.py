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
             cut_w=2.6, cut_mask=5.5, crop=False):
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
    if crop:
        (left, upper), (right, lower) = xy.min(axis=0) - [27, 14], xy.max(axis=0) + [27, 14]
        ax.set(xlim=(left, right), ylim=(lower, upper))
        scale = min(ax.bbox.width/(right-left), ax.bbox.height/(lower-upper)) * 72 / ax.figure.dpi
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
    height, low = 5.05, -.48
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(low, low + height))
    ax.axis("off")
    target = case["candidates"]["target"]

    def t(x, y, s, size=6.4, color=INK, weight="normal", ha="left", va="top", style="normal"):
        ax.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, style=style, linespacing=1.2, zorder=6)

    def arrow(*points, color=INK, lw=.95):
        """A line through the points with a head on the last segment."""
        x, y = zip(*points)
        ax.plot(x[:-1], y[:-1], color=color, lw=lw, zorder=3, solid_capstyle="butt", solid_joinstyle="miter")
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))

    def inset(x, y, w, h):
        return fig.add_axes([x/W, (y-low)/height, w/W, h/height])

    def total(x, y):
        ax.add_patch(Circle((x, y), .125, fc="white", ec=INK, lw=.9, zorder=5))
        t(x, y-.005, r"$\Sigma$", 8, ha="center", va="center")

    def dot(x, y, color=INK):
        ax.add_patch(Circle((x, y), .026, fc=color, ec="none", zorder=5))

    def chevron(x0, x1, title, color):
        y0, y1, tip = 4.07, 4.31, .09
        ax.fill([x0, x1-tip, x1, x1-tip, x0, x0+tip], [y0, y0, (y0+y1)/2, y1, y1, (y0+y1)/2], color=color, lw=0, zorder=2)
        t(x0+tip+.06, (y0+y1)/2-.005, title, 7.0, "white", "bold", va="center")

    mz, intensity = np.array(case["peaks"]).T
    single = np.array(target["single_match"])
    either = single | np.array(target["additional_two_cut_match"])

    def spectrum(x, y, w, h, matched=None, pictured=None, size=5.8):
        """The measured peaks; with `matched`, on a square-root scale with the matched peaks coloured."""
        spec = inset(x, y, w, h)
        if matched is None:
            spec.vlines(mz, 0, intensity, color=INK, lw=.8)
            spec.set_xticks([50, 100, 150])
            spec.tick_params(axis="x", labelsize=size, length=2, pad=1.1)
        else:
            root = np.sqrt(intensity)
            spec.vlines(mz[~matched], 0, root[~matched], color=FADE, lw=.9)
            spec.vlines(mz[matched], 0, root[matched], color=ORANGE, lw=1.3, zorder=3)
            spec.set_xticks([])
            spec.plot(mz[pictured], root[pictured] + .13, marker="v", ms=3.6, color=ORANGE, mec="none", clip_on=False)
        spec.set(xlim=(30, 172), ylim=(0, 1.04), yticks=[])
        for side in ("top", "right", "left"):
            spec.spines[side].set_visible(False)

    def network(x, title, note, cut, matched):
        t(x, 3.10, title, 7.2, ORANGE, "bold")
        example = target["examples"][cut]
        molecule(inset(x-.03, 2.39, .90, .56), target["small"], example["atoms"], example["cut_bonds"],
                 target["bonds"], halo="#eec0a6", halo_lw=13, cut_w=3.6, cut_mask=7.4, crop=True)
        spectrum(x+.92, 2.44, .56, .50, matched, example["peak"])
        t(x+1.48, 2.38, note, 6.2, MUTED, ha="right")

    # A: two kinds of evidence rank every candidate, then a sharper pair reranks the best 32
    heading(fig, .006, .988, "A", "TwinCut inference")
    top, bottom, middle = 3.56, 2.68, 3.12
    chevron(.04, 1.30, "Input", MUTED)
    chevron(1.27, 4.03, "Stage 1: rank all candidates", INK)
    chevron(4.00, 6.13, "Stage 2: rerank the top 32", INK)
    chevron(6.10, 7.03, "Ranking", TEAL)

    t(.05, 3.99, "measured spectrum", 6.4, MUTED)
    spectrum(.07, 3.40, .98, .46)
    t(.05, 3.19, "up to 256 candidates", 6.4, MUTED)
    for y, name in ((2.63, "target"), (2.15, "rival")):
        molecule(inset(.10, y, .90, .48), case["candidates"][name]["small"], crop=True)
    ax.plot([1.25, 1.25], [bottom, top], color=INK, lw=.95, zorder=3)
    for y in (top, bottom):
        arrow((1.10, y), (1.40, y))
        dot(1.25, y)

    # fingerprint expert: the predicted bits above one candidate's bits
    t(1.46, 3.98, "MIST fingerprint similarity", 7.2, BLUE, "bold")
    predicted = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1])
    candidate = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0])
    for y, label, bits in ((3.61, "predicted", predicted), (3.41, "candidate", candidate)):
        t(1.46, y+.05, label, 6.2, MUTED, va="center")
        for k, bit in enumerate(bits):
            ax.add_patch(Circle((2.03+.077*k, y+.05), .031, fc=BLUE if bit else "white", ec=BLUE, lw=.55, zorder=3))
    network(1.46, "Single-cut GNN", f"{single.sum()} of {len(mz)} peaks matched", "single", single)
    network(4.06, "Two-cut GNN", f"{either.sum()} of {len(mz)} peaks matched", "ring", either)

    # the fingerprint scores serve both stages
    left, right = 3.21, 5.80
    arrow((2.98, top), (right, top), (right, middle+.125), color=BLUE)
    arrow((left, top), (left, middle+.125), color=BLUE)
    dot(left, top, BLUE)
    t(4.88, top+.05, "same MIST scores,\nrescaled within the 32", 6.4, BLUE, ha="center", va="bottom")
    for x, start, label in ((left, 3.00, "$s_1$"), (right, 5.60, "$s_2$")):
        arrow((start, bottom), (x, bottom), (x, middle-.125), color=ORANGE)
        total(x, middle)
        t(x-.05, bottom+.17, label, 6.8, ORANGE, va="center", ha="right")
        t(x-.05, top-.16, r"$s^{\mathrm{bal}}$" "\n" r"$s^{\mathrm{wh}}$", 6.2, BLUE, va="center", ha="right")

    # stage 1 ends in a ranked list that is cut at 32
    x0, x1, y0, step = 3.50, 3.74, 3.40, .068
    arrow((left+.125, middle), (x0-.035, middle))
    for k in range(10):
        ax.add_patch(Rectangle((x0, y0-step*k), x1-x0, .042, fc="#8d9ca5", ec="none", zorder=3))
    for k in range(3):
        ax.add_patch(Circle(((x0+x1)/2, y0-step*10.1-.045*k), .009, fc="#8d9ca5", ec="none", zorder=3))
    cut = y0 - step*10.1 - .155
    ax.plot([x0-.06, x1+.06], [cut, cut], color=INK, lw=.8, ls=(0, (2, 1.4)), zorder=3)
    for k in range(4):
        ax.add_patch(Rectangle((x0, cut-.085-step*k), x1-x0, .042, fc="#dfe5e8", ec="none", zorder=3))
    ax.plot([x1+.04, x1+.08, x1+.08, x1+.04], [y0+.04, y0+.04, cut+.04, cut+.04], color=INK, lw=.8, zorder=3)
    arrow((x1+.08, middle), (3.92, middle), (3.92, bottom), (4.04, bottom))
    t(3.87, 3.34, "top 32", 6.4, weight="bold", va="center")

    arrow((right+.125, middle), (6.10, middle))
    for rank, name, y, color in ((1, "target", 3.27, TEAL), (2, "rival", 2.50, MUTED)):
        molecule(inset(6.18, y, .83, .50), case["candidates"][name]["small"], crop=True)
        ax.add_patch(Circle((6.26, y+.59), .08, fc=color, ec="none", zorder=5))
        t(6.26, y+.587, str(rank), 6.4, "white", "bold", ha="center", va="center")
    t(6.39, 3.86, "reference", 6.2, TEAL, "bold", va="center")
    for y in (2.40, 2.33, 2.26):
        ax.add_patch(Circle((6.60, y), .014, fc=MUTED, ec="none", zorder=5))

    # B: the inside of both networks
    ax.plot([.04, 7.01], [2.09, 2.09], color=GRID, lw=.7)
    heading(fig, .006, (2.02-low)/height, "B", "Inside the two networks")

    def neurons(x, sizes, y, gap, dx, color):
        """Fully connected layers drawn as columns of units."""
        columns = [[(x+dx*k, y+gap*(m-(n-1)/2)) for m in range(n)] for k, n in enumerate(sizes)]
        for a, b in zip(columns, columns[1:]):
            for u in a:
                for v in b:
                    ax.plot(*zip(u, v), color=color, lw=.35, alpha=.45, zorder=2)
        for column in columns:
            for u in column:
                ax.add_patch(Circle(u, .038, fc="white", ec=color, lw=.9, zorder=4))

    def caption(x, y, text):
        t(x, y, text, 6.2, MUTED, ha="center")

    # MIST: peaks become tokens, the transformer relates them, and the output is a fingerprint
    lane = 1.36
    t(.05, 1.80, "MIST", 7.4, BLUE, "bold")
    t(.42, 1.795, "pretrained, frozen", 6.2, MUTED)
    spectrum(.07, 1.16, .92, .40)
    caption(.53, .98, "spectrum")
    arrow((1.08, lane), (1.34, lane), color=BLUE)
    for k, label in enumerate((r"$\mathrm{C_6H_6N_3O^+}$", r"$\mathrm{C_5H_6N_3^+}$", r"$\mathrm{C_4H_5N_2^+}$", "precursor")):
        y = lane + .255 - .17*k
        ax.add_patch(FancyBboxPatch((1.42, y-.06), .56, .12, boxstyle="round,pad=0,rounding_size=.06",
                                    fc=PALE, ec=BLUE, lw=.6, zorder=3))
        t(1.70, y-.003, label, 5.8, BLUE, ha="center", va="center")
    caption(1.70, .98, "peaks with formulas")
    arrow((2.06, lane), (2.32, lane), color=BLUE)
    neurons(2.48, (5, 5, 5), lane, .145, .33, BLUE)
    caption(2.81, .98, "transformer")
    arrow((3.24, lane), (3.50, lane), color=BLUE)
    for y, bits in ((lane+.11, predicted), (lane-.11, candidate)):
        for k, bit in enumerate(bits):
            ax.add_patch(Circle((3.66+.095*k, y), .038, fc=BLUE if bit else "white", ec=BLUE, lw=.6, zorder=3))
    caption(4.18, lane+.31, "predicted fingerprint")
    caption(4.18, lane-.21, "candidate fingerprint")
    arrow((4.86, lane), (5.12, lane), color=BLUE)
    t(5.22, lane+.19, "similarity to each candidate", 6.4)
    t(5.22, lane+.03, r"balanced $s^{\mathrm{bal}}$, whitened $s^{\mathrm{wh}}$", 6.4, BLUE)

    # GNN: atoms exchange messages, each allowed cut gets a rate, and its mass is held against the peaks
    ax.plot([.05, 7.0], [.80, .80], color=GRID, lw=.6, ls=(0, (2, 2)))
    lane = .10
    t(.05, .73, "GNN", 7.4, ORANGE, "bold")
    t(.40, .725, "trained in this work", 6.2, MUTED)
    molecule(inset(.03, lane-.25, .94, .54), target["small"], crop=True)
    caption(.50, -.28, "candidate")
    arrow((1.03, lane), (1.25, lane), color=ORANGE)

    nodes = np.array(target["small"]["atom_xy"])
    nodes = (nodes - (nodes.min(axis=0) + nodes.max(axis=0))/2) * [.0039, -.0039]
    for k in range(4):
        layer = nodes + [1.58 + .62*(k % 2), lane + (.22 if k < 2 else -.16)]
        t(1.30 + .62*(k % 2), lane + (.34 if k < 2 else -.04), str(k+1), 5.8, MUTED)
        for u, v in target["bonds"]:
            ax.plot(*layer[[u, v]].T, color=ORANGE, lw=.8, zorder=2)
        for x, y in layer:
            ax.add_patch(Circle((x, y), .023, fc=plt.cm.Oranges(.04+.22*k), ec=ORANGE, lw=.6, zorder=3))
    caption(1.91, -.28, "four message-passing layers")
    arrow((2.53, lane), (2.68, lane), color=ORANGE)

    for y, name, label, note, used in (
            (.35, "single", "single cut", r"$h\in\{-1,0,+1\}$", "stages 1 and 2"),
            (-.07, "bridge", "two bridge bonds", r"$h\in\{-2,0,+2\}$", "stage 2 only"),
            (-.49, "ring", "two ring bonds", r"$h\in\{-2,0,+2\}$", "stage 2 only")):
        example = target["examples"][name]
        molecule(inset(2.68, y, .80, .42), target["small"], example["atoms"], example["cut_bonds"],
                 target["bonds"], halo="#eec0a6", halo_lw=13, cut_w=3.8, cut_mask=7.8, crop=True)
        t(3.48, y+.345, label, 6.2)
        t(3.48, y+.235, note, 6.0, MUTED)
        t(3.48, y+.125, used, 6.0, ORANGE, "bold")
    arrow((4.24, lane), (4.40, lane), color=ORANGE)
    neurons(4.52, (5, 4, 3), lane, .145, .24, ORANGE)
    caption(4.76, -.28, "rate of each cut")
    t(4.88, .70, "adduct, instrument,\nenergy", 6.2, MUTED, ha="center")
    arrow((5.00, .46), (5.00, .31), color=MUTED, lw=.7)
    arrow((5.10, lane), (5.32, lane), color=ORANGE)

    ring = target["examples"]["ring"]
    measured, error = mz[ring["peak"]], ring["mass_error_mda"]
    sigma = 1000 * max(.0025, ring["mz"] * 12e-6)
    win = inset(5.40, -.14, 1.34, .52)
    mass = np.linspace(-15, 15, 600)
    curve = np.exp(-.5*((mass+error)/sigma)**2)
    win.axvspan(-5*sigma, 5*sigma, color=PEACH, lw=0, zorder=0)
    win.fill_between(mass, curve, color="#eec0a6", lw=0, zorder=1)
    win.plot(mass, curve, color=ORANGE, lw=1.1, zorder=3)
    win.vlines(0, 0, 1.16, color=INK, lw=1.2, zorder=4)
    win.set(xlim=(-15, 15), ylim=(0, 1.3), xticks=[-10, 0, 10], yticks=[])
    win.tick_params(axis="x", labelsize=5.8, length=2, pad=1.1)
    for side in ("top", "right", "left"):
        win.spines[side].set_visible(False)
    t(5.44, .66, f"ring-cut piece\n{measured-error/1000:.4f}", 6.2, ORANGE)
    t(6.70, .66, f"measured\n{measured:.4f}", 6.2, ha="right")
    caption(6.07, -.28, "mass difference (mDa)")
    arrow((6.76, lane), (6.96, lane), color=ORANGE)
    t(6.85, lane+.075, "$s_1$, $s_2$", 6.6, ORANGE, ha="center", va="bottom")
    win.text(-5*sigma+.5, 1.26, r"$\pm5\sigma$", fontsize=5.8, color=MUTED, va="top")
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
        fig.text(.263+off, .455, f"Matches within 5σ: {one} single-cut, {two} two-cut · {near} peaks within {TIGHT}σ",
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
