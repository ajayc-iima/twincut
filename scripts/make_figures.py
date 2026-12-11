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
BLUE, TEAL, ORANGE = "#1f5c9e", "#12876a", "#a34824"  # MIST, TwinCut, graph networks
PALE, PEACH = "#e8f2f4", "#f9eee6"
FADE, HALO = "#b3bec4", "#f3d5c3"
UNMATCHED, PALE_BLUE, PALE_ORANGE = "#89969c", "#a9c1d6", "#e2b9a5"
COHORTS = ("Validation", "MassBank", "GNPS", "Fresh GNPS")
EXTERNAL = (("massbank", "MassBank", "#7a4b94", "s"), ("gnps", "GNPS", "#b5830f", "^"),
            ("gnps_fresh", "Fresh GNPS", INK, "o"))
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
             cut_w=2.6, cut_mask=5.5, crop=False, mask="white", pad=5):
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
        outline = []
        for element in art.findall("{http://www.w3.org/2000/svg}path"):
            pen = RecordingPen()
            parse_path(element.attrib["d"], pen)
            outline += [point for _, args in pen.value for point in args]
        (left, upper), (right, lower) = np.min(outline, axis=0) - pad, np.max(outline, axis=0) + pad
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
        ax.plot(*across.T, color=mask, lw=scale*cut_mask, solid_capstyle="butt", zorder=3)
        ax.plot(*across.T, color=ORANGE, lw=scale*cut_w, ls=(0, (1.6, 1)), zorder=4)


def method(case):
    height, low = 5.15, -.53
    ground = "#f4f7f8"
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(low, low + height))
    ax.axis("off")
    target = case["candidates"]["target"]

    def t(x, y, s, size=6.4, color=INK, weight="normal", ha="left", va="top", style="normal"):
        ax.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, style=style, linespacing=1.2, zorder=6)

    def arrow(*points, color=INK, lw=.95):
        """A line through the points, rounded at each corner, with a head on the last segment."""
        points = [np.array(point, float) for point in points]
        path, codes, start = [points[0]], [DrawingPath.MOVETO], points[0]
        for before, corner, after in zip(points, points[1:], points[2:]):
            enter = corner + .06*(before-corner)/np.linalg.norm(before-corner)
            start = corner + .06*(after-corner)/np.linalg.norm(after-corner)
            path += [enter, corner, start]
            codes += [DrawingPath.LINETO, DrawingPath.CURVE3, DrawingPath.CURVE3]
        if len(path) > 1:
            ax.add_patch(PathPatch(DrawingPath(path, codes), fc="none", ec=color, lw=lw, capstyle="butt", zorder=3))
        ax.annotate("", xy=points[-1], xytext=start, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7))

    def inset(x, y, w, h):
        return fig.add_axes([x/W, (y-low)/height, w/W, h/height])

    def total(x, y):
        ax.add_patch(Circle((x, y), .125, fc="white", ec=INK, lw=.9, zorder=5))
        t(x, y-.005, r"$\Sigma$", 8, ha="center", va="center")

    def dot(x, y, color=INK):
        ax.add_patch(Circle((x, y), .026, fc=color, ec="none", zorder=5))

    def chevron(x0, x1, y0, title, color):
        y1, tip = y0+.24, .09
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
        spec.patch.set_alpha(0)
        spec.set(xlim=(30, 172), ylim=(0, 1.04), yticks=[])
        for side in ("top", "right", "left"):
            spec.spines[side].set_visible(False)

    def neurons(x, sizes, y, gap, dx, color):
        """Fully connected layers drawn as columns of units."""
        columns = [[(x+dx*k, y+gap*(m-(n-1)/2)) for m in range(n)] for k, n in enumerate(sizes)]
        for a, b in zip(columns, columns[1:]):
            for u in a:
                for v in b:
                    ax.plot(*zip(u, v), color=color, lw=.55, alpha=.4, zorder=2)
        for column in columns:
            for u in column:
                ax.add_patch(Circle(u, .036, fc="white", ec=color, lw=.85, zorder=4))

    def caption(x, y, text, size=6.0):
        t(x, y, text, size, MUTED, ha="center")

    nodes = np.array(target["thumb"]["atom_xy"])
    nodes = (nodes - (nodes.min(axis=0) + nodes.max(axis=0))/2) * [.0037, -.0037]

    def gnn(y, title, note, layers, leave, matched, pictured):
        """One forward network: atoms exchange messages, each cut gets a rate, its mass is held against the peaks."""
        t(1.30, y+.62, title, 7.2, ORANGE, "bold")
        t(*((2.21, y+.612) if title.startswith("Single") else (1.30, y+.50)), note, 6.0, MUTED)
        for k in range(4):
            layer = nodes + [1.60 + .58*(k % 2), y + (.17 if k < 2 else -.19)]
            for u, v in target["bonds"]:
                ax.plot(*layer[[u, v]].T, color=ORANGE, lw=.8, zorder=2)
            for a, b in layer:
                ax.add_patch(Circle((a, b), .022, fc=plt.cm.Oranges(.04+.22*k), ec=ORANGE, lw=.6, zorder=3))
        caption(1.89, y-.42, layers)
        arrow((2.44, y), (2.56, y), color=ORANGE)
        arrow((leave, y), (4.15, y), color=ORANGE)
        neurons(4.22, (4, 3, 2), y, .15, .16, ORANGE)
        caption(4.36, y-.28, "rate of\neach cut")
        t(4.54, y+.60, "adduct,\ninstrument,\nenergy", 5.8, MUTED, ha="center")
        arrow((4.54, y+.28), (4.54, y+.135), color=MUTED, lw=.7)
        arrow((4.61, y), (4.73, y), color=ORANGE)
        spectrum(4.76, y-.24, .56, .50, matched, pictured)
        caption(5.04, y-.28, f"{matched.sum()} of {len(mz)} peaks\nwithin $5\\sigma$")

    def cut(y, name, lines, h=.50):
        example = target["examples"][name]
        molecule(inset(2.56, y-h/2, .92, h), target["thumb"], example["atoms"], example["cut_bonds"],
                 target["bonds"], halo="#eec0a6", halo_lw=13, cut_w=3.6, cut_mask=7.4, crop=True, mask=ground)
        t(3.44, y, lines, 6.0, va="center")

    # a pale ground groups each stage under its header
    for left, right, bottom, top, color in ((1.22, 7.03, 2.075, 4.36, ground), (1.22, 5.86, -.05, 1.50, ground),
                                            (5.98, 7.03, -.05, 1.50, "#eef6f4")):
        ax.add_patch(Rectangle((left, bottom), right-left, top-bottom, fc=color, ec="none", zorder=0))
    chevron(.04, 1.17, 4.36, "Input", MUTED)
    chevron(1.22, 7.03, 4.36, "Stage 1: rank all candidates", INK)
    r1, r2, r3 = 3.78, 2.60, .74
    middle = (r1+r2)/2

    # input: the spectrum and the candidates go to both experts
    t(.05, 4.27, "measured spectrum", 6.4, MUTED)
    spectrum(.07, 3.66, .92, .45)
    caption(.53, 3.44, r"$\mathrm{C_{12}H_{11}N_3O_2}$, $\mathrm{[M{+}H]^+}$", 6.6)
    t(.05, 3.22, "up to 256 candidates", 6.4, MUTED)
    for y, name in ((2.57, "target"), (2.06, "rival")):
        molecule(inset(.06, y, .94, .50), case["candidates"][name]["thumb"], crop=True)
    ax.plot([1.13, 1.13], [r2, r1], color=INK, lw=.95, zorder=3)
    for y in (r1, r2):
        arrow((1.02, y), (1.28, y))
        dot(1.13, y)

    # MIST: peaks become formula tokens, the transformer relates them, and the output is a fingerprint
    t(1.30, 4.27, "MIST", 7.2, BLUE, "bold")
    t(1.64, 4.262, "frozen transformer, 72.3 M parameters", 6.0, MUTED)
    for k, label in enumerate((r"$\mathrm{C_6H_6N_3O^+}$", r"$\mathrm{C_5H_6N_3^+}$", r"$\mathrm{C_4H_5N_2^+}$", "precursor")):
        y = r1 + .2475 - .165*k
        ax.add_patch(FancyBboxPatch((1.34, y-.068), .60, .136, boxstyle="round,pad=0,rounding_size=.068",
                                    fc=PALE, ec=BLUE, lw=.6, zorder=3))
        t(1.64, y-.003, label, 6.6 if "_" in label else 6.2, BLUE, ha="center", va="center")
    caption(1.64, r1-.38, "peak formulas")
    arrow((2.04, r1), (2.40, r1), color=BLUE)
    attention = np.array([[.9, .3, .1, .5], [.2, .8, .4, .6], [.1, .5, .9, .3], [.7, .4, .2, 1.]])
    shades = plt.matplotlib.colors.LinearSegmentedColormap.from_list("attention", [PALE, BLUE])
    for k in range(4):  # the last of the four layers is drawn in front
        for (a, b), value in np.ndenumerate(np.roll(attention, 3-k, axis=1)):
            ax.add_patch(Rectangle((2.50+.06*(3-k)+.115*b, r1+.255-.06*k-.115*a), .115, .115, fc=shades(value), ec="white", lw=.5, zorder=2+.1*k))
    caption(2.80, r1-.38, "4 self-attention layers")
    arrow((3.20, r1), (3.38, r1), color=BLUE)
    predicted = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    candidate = [1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0]
    for y, bits in ((r1+.10, predicted), (r1-.10, candidate)):
        for k, bit in enumerate(bits):
            ax.add_patch(Circle((3.45+.088*k, y), .035, fc=BLUE if bit else "white", ec=BLUE, lw=.6, zorder=3))
    caption(3.93, r1+.29, "predicted fingerprint")
    caption(3.93, r1-.19, "candidate fingerprint")
    arrow((4.52, r1), (4.72, r1), color=BLUE)
    t(5.05, r1, "fingerprint\nsimilarity", 6.0, BLUE, ha="center", va="center")

    gnn(r2, "Single-cut GNN", "0.18 M parameters, average of 3 runs", "4 message-passing layers", 3.92, single, target["examples"]["single"]["peak"])
    cut(r2, "single", "single cut\n0 or ±1 H")

    # stage 1 fuses three scores into a ranked list that is cut at 32
    x = 5.60
    arrow((x, r1), (x, middle+.125), color=BLUE)
    arrow((5.36, r2), (x, r2), (x, middle-.125), color=ORANGE)
    total(x, middle)
    t(x-.05, r1-.23, r"$s^{\mathrm{bal}}$" "\n" r"$s^{\mathrm{wh}}$", 6.8, BLUE, va="center", ha="right")
    t(x-.05, r2+.22, "$s_1$", 6.8, ORANGE, va="center", ha="right")
    t(x-.16, middle, "3 weights\nper ion", 6.0, MUTED, ha="right", va="center")
    x0, x1, y0, step = 5.94, 6.18, 3.58, .068
    arrow((x+.125, middle), (x0-.035, middle))
    for k in range(10):
        ax.add_patch(Rectangle((x0, y0-step*k), x1-x0, .042, fc="#8d9ca5", ec="none", zorder=3))
    for k in range(3):
        ax.add_patch(Circle(((x0+x1)/2, y0-step*10.1-.045*k), .009, fc="#8d9ca5", ec="none", zorder=3))
    edge = y0 - step*10.1 - .155
    ax.plot([x0-.06, x1+.06], [edge, edge], color=INK, lw=.8, ls=(0, (2, 1.4)), zorder=3)
    for k in range(4):
        ax.add_patch(Rectangle((x0, edge-.085-step*k), x1-x0, .042, fc="#dfe5e8", ec="none", zorder=3))
    ax.plot([x1+.04, x1+.08, x1+.08, x1+.04], [y0+.04, y0+.04, edge+.04, edge+.04], color=INK, lw=.8, zorder=3)
    t(x1+.13, middle+.09, "top 32", 6.4, weight="bold", va="bottom")

    caption((x0+x1)/2, 2.42, "dropped")

    # the 32 best start the second row, where a network with two-bond cuts replaces the first one
    back = 2.01
    arrow((x1+.08, middle), (6.36, middle), (6.36, back), (.52, back), (.52, 1.24))
    chevron(1.22, 5.46, 1.50, "Stage 2: rerank the top 32", INK)
    for k in range(10):
        ax.add_patch(Rectangle((.40, 1.14-step*k), .24, .042, fc="#8d9ca5", ec="none", zorder=3))
    for k in range(3):
        ax.add_patch(Circle((.52, 1.14-step*10.1-.045*k), .009, fc="#8d9ca5", ec="none", zorder=3))
    caption(.52, .30, "32 candidates,\nsame spectrum")
    arrow((.74, r3), (1.28, r3))
    gnn(r3, "Two-cut GNN", "0.21 M parameters", "4 message-passing layers,\nfine-tuned from stage 1", 4.06, either, target["examples"]["ring"]["peak"])
    cut(r3+.50, "single", "single cut,\nas in stage 1", .48)
    cut(r3, "bridge", "+ two bridge\nbonds\n0 or ±2 H", .48)
    cut(r3-.50, "ring", "+ two ring\nbonds\n0 or ±2 H", .48)
    ax.plot([4.02, 4.06, 4.06, 4.02], [r3+.62, r3+.62, r3-.62, r3-.62], color=ORANGE, lw=.8, zorder=3)

    # the fingerprint scores serve both stages
    over = 1.91
    arrow((5.36, r1), (6.90, r1), (6.90, over), (x, over), (x, r3+.125), color=BLUE)
    dot(x, r1, BLUE)
    t(6.25, over-.04, "same MIST scores, rescaled", 6.0, BLUE, ha="center")
    arrow((5.36, r3), (x-.125, r3), color=ORANGE)
    total(x, r3)
    caption(x, r3-.16, "3 weights\nper ion")
    t(x-.05, r3+.40, r"$s^{\mathrm{bal}}$" "\n" r"$s^{\mathrm{wh}}$", 6.8, BLUE, va="center", ha="right")
    t(5.41, r3+.10, "$s_2$", 6.8, ORANGE, va="center", ha="center")

    arrow((x+.125, r3), (5.94, r3))
    chevron(5.98, 7.03, 1.50, "Ranking", TEAL)
    for rank, name, y, color in ((1, "target", .80, TEAL), (2, "rival", .14, MUTED)):
        molecule(inset(6.10, y-.04, .94, .52), case["candidates"][name]["thumb"], crop=True)
        ax.add_patch(Circle((6.12, y+.52), .075, fc=color, ec="none", zorder=5))
        t(6.12, y+.517, str(rank), 6.2, "white", "bold", ha="center", va="center")
    t(6.24, 1.32, "reference", 6.2, TEAL, "bold", va="center")

    # what each part learned from
    ax.plot([.04, 7.03], [-.11, -.11], color=GRID, lw=.6)
    chevron(.04, 1.17, -.43, "Training", MUTED)
    for x, title, body, color in (
            (1.30, "MIST", "MassSpecGym training spectra and\nspectra simulated for 4 million molecules", BLUE),
            (3.14, "GNNs", "22,721 MassSpecGym training molecules,\nranked against same-formula candidates", ORANGE),
            (5.22, "Fitted weights", "MassSpecGym validation spectra,\nfrozen for test and external sets", INK)):
        t(x, -.16, title, 6.8, color, "bold")
        t(x, -.28, body, 6.0, MUTED)
    save(fig, "fig1_method")


def accuracy(t, fold, stage1_test):
    """Hit@1 of every primary system, and where the reference finished, on all five sets."""
    height = 3.12
    fig = plt.figure(figsize=(W, height))
    model, plain = "Two-expert cascade (12 weights)", "MIST cosine (published scoring)"
    tested = {"systems": {model: fold["systems"]["two-expert cascade (12 weights)"]["tie_credited"],
                          plain: fold["systems"]["MIST cosine"]["tie_credited"], "Stage 1 (6 weights)": stage1_test},
              "shortlist_recall": fold["shortlist_recall"], "spectra": fold["spectra"]}
    blocks = [t["validation"], tested, *(t["external"][k] for k, *_ in EXTERNAL)]
    methods = [(plain, "MIST alone", BLUE, "s", BLUE), ("Stage 1 (6 weights)", "stage 1 only", TEAL, "D", "white"),
               ("40-weight ensemble", "ensemble", MUTED, "^", MUTED), (model, "TwinCut", TEAL, "o", TEAL)]
    a = fig.add_axes([.163, .235, .365, .665])
    b = fig.add_axes([.588, .235, .385, .665])
    heading(fig, .012, .985, "A", "Reference ranked first")
    heading(fig, .556, .985, "B", "Where the reference finished")
    pos = np.arange(5)[::-1]
    for (name, _, color, marker, fill), off in zip(methods, [.27, .09, -.09, -.27]):
        for i, block in enumerate(blocks):
            if name not in block["systems"]:
                continue
            s = block["systems"][name]
            lo, hi = np.array(s["top1_ci"]) * 100
            y = pos[i] + off
            a.hlines(y, lo, hi, color=color, lw=1.0)
            a.plot(100 * s["top1"], y, marker, ms=4.0, color=color, mfc=fill, mew=.9)
            if name == model:
                a.text(hi+.5, y, f"{100*s['top1']:.1f}", size=7.2, weight="bold", va="center")
    hit = 100 * np.array([block["systems"][model]["top1"] for block in blocks])
    reach = 100 * np.array([block["shortlist_recall"] for block in blocks])
    left = np.zeros(5)
    palette = [TEAL, "#a9d3c6", "#e4e9e9"]
    for width, color, fg in zip((hit, reach-hit, 100-reach), palette, ("white", INK, INK)):
        b.barh(pos, width, left=left, height=.58, color=color, edgecolor="white", lw=.9)
        for x, extent, y in zip(left, width, pos):
            b.text(x + extent/2, y, f"{extent:.1f}", ha="center", va="center", fontsize=7.4, color=fg)
        left += width
    a.set(yticks=[], xlim=(24, 64), xticks=[30, 40, 50, 60], xlabel="Hit@1 per spectrum (%)")
    for y, name, block in zip(pos, ("Validation", "Test", "MassBank", "GNPS", "Fresh GNPS"), blocks):
        a.annotate(name, (0, y), (-5, 5), xycoords=("axes fraction", "data"), textcoords="offset points",
                   ha="right", va="center", size=8.3)
        a.annotate(f"{block['spectra']:,} spectra", (0, y), (-5, -5), xycoords=("axes fraction", "data"),
                   textcoords="offset points", ha="right", va="center", size=6.6, color=MUTED)
    b.set(yticks=[], xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Share of spectra (%)")
    for ax in (a, b):
        ax.set_ylim(-.53, 4.53)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
    for y in (.5, 1.5, 2.5, 3.5):
        a.axhline(y, color=GRID, lw=.65)
    fig.legend(handles=[key(n, c, m, "", f) for _, n, c, m, f in methods], loc="lower left",
               bbox_to_anchor=(.03, -.022), ncol=4, columnspacing=.9, handletextpad=.1, fontsize=7.4)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in zip(
        palette, ("ranked first", "2nd to 32nd", "dropped in stage 1"))], loc="lower right",
        bbox_to_anchor=(.99, -.022), ncol=3, columnspacing=.9, handlelength=.9, handletextpad=.35, fontsize=7.4)
    save(fig, "fig2_accuracy")


def contrasts(t, fresh):
    fig = plt.figure(figsize=(W, 2.95))
    bottom, tall = .165, .70
    a = fig.add_axes([.278, bottom, .358, tall])
    a.patch.set_visible(False)
    rows = [t["validation"]["contrasts"]["cascade - ensemble"]]
    rows.extend(t["external"][k]["contrasts"]["cascade - ensemble"] for k in ("massbank", "gnps"))
    rows.extend([t["pooled"]["Two-expert cascade (12 weights) - 40-weight ensemble"],
                 fresh["hypotheses"]["H1 (primary)"]])
    sizes = [t["validation"], t["external"]["massbank"], t["external"]["gnps"],
             t["pooled"]["Two-expert cascade (12 weights) - 40-weight ensemble"], t["external"]["gnps_fresh"]]
    labels = ["Validation", "MassBank", "GNPS", "MassBank + GNPS", "Fresh GNPS (confirmatory)"]
    a.axvspan(0, 5.4, color="#eef6f3", zorder=-2)
    a.axhspan(-.5, .5, color="#d9ece5", zorder=-1)
    a.axvline(0, color=INK, lw=.9)
    # the first external protocol required the per-spectrum lower bound to stay above -1 on both cohorts
    a.plot([-1, -1], [1.5, 3.5], color=MUTED, lw=.9, ls=(0, (1, 1.6)))
    a.text(-1.07, 2.5, "registered\nmargin", size=6.4, color=MUTED, ha="right", va="center", linespacing=1.05)
    fig.text(.012, .985, "TwinCut minus the 40-weight ensemble, paired difference in Hit@1", size=9.0, weight="bold", va="top")
    a.annotate("ensemble better", (0, 1), (-5, 4), xycoords=("data", "axes fraction"), textcoords="offset points",
               size=7.0, color=MUTED, ha="right")
    a.annotate("TwinCut better", (0, 1), (5, 4), xycoords=("data", "axes fraction"), textcoords="offset points",
               size=7.0, color=TEAL, ha="left", weight="bold")
    cols = [.737, .909]
    styles = [(MUTED, "s", "white"), (TEAL, "o", TEAL)]
    for x, name, (color, marker, fill) in zip(cols, ["per spectrum", "per molecule"], styles):
        fig.text(x+.012, bottom+tall+.022, name, weight="bold", ha="center", fontsize=7.6)
        fig.add_artist(Line2D([x-.062], [bottom+tall+.035], marker=marker, color=color, mfc=fill, ms=4.5,
                              transform=fig.transFigure))
    for i, (row, size) in enumerate(zip(rows, sizes)):
        y = 4 - i
        spec = row if i != 4 else row["per_spectrum"]
        a.annotate(labels[i], (0, y), (-6, 5), xycoords=("axes fraction", "data"), textcoords="offset points", ha="right",
                   va="center", size=8.1, weight="bold" if i == 4 else "normal")
        a.annotate(f"{size['spectra']:,} spectra, {size['molecules']:,} molecules", (0, y), (-6, -5.5), ha="right",
                   xycoords=("axes fraction", "data"), textcoords="offset points", va="center", size=6.4, color=MUTED)
        for j, (d, ci) in enumerate(((spec["diff"], spec["ci"]), (row["diff_macro"], row["ci_macro"]))):
            lo, hi = np.array(ci) * 100
            cy = y + (.16 if j == 0 else -.16)
            color, marker, fill = styles[j]
            a.hlines(cy, lo, hi, color=color, lw=1.2)
            a.plot(d*100, cy, marker, color=color, ms=4.7, mfc=fill)
            fig.text(cols[j], bottom + tall*(y + .5)/5, minus(f"{d*100:+.2f} [{lo:.2f}, {hi:.2f}]"),
                     ha="center", va="center", fontsize=7.2, weight="bold" if (i == 4 and j == 1) else "normal")
    for y in (.5, 1.5, 2.5, 3.5):
        fig.add_artist(Line2D([.012, .995], [bottom + tall*(y+.5)/5]*2, color=GRID, lw=.65, transform=fig.transFigure, zorder=-3))
    a.set(yticks=[], ylim=(-.5, 4.5), xlim=(-2.7, 5.4), xticks=[-2, 0, 2, 4], xlabel="Difference (percentage points)")
    a.spines["left"].set_visible(False)
    save(fig, "fig3_vs_stack")


def controls(val, test, fixed):
    """Hit@1 when the measured spectrum is replaced for one or both experts; bars on one shared scale."""
    fig = plt.figure(figsize=(W, 2.5))
    va, te = val["swap"]["arms"], test["arms"]
    rows = [("both", "matched", "matched", TEAL), ("GNN only", "MIST only", "swap_mist_only", ORANGE),
            ("MIST only", "forward expert only", "swap_forward_only", BLUE),
            ("neither", "both experts read the donor spectrum", "swap_both", MUTED)]
    pos = [5, 4, 3, 2, .75, -.15]
    for i, (block, cohort, title) in enumerate(((va, "validation", "Validation"), (te, "test", "MassSpecGym test"))):
        ax = fig.add_axes([[.152, .622][i], .17, .372, .70])
        heading(fig, [.012, .568][i], .985, "AB"[i], title)
        for y, row in zip(pos, rows):
            arm = block[row[1+i]]
            value = 100 * arm["top1"]
            ax.barh(y, value, height=.62, color=row[3])
            ax.text(value+1, y, f"{value:.1f}", va="center", size=7.8, weight="bold")
            if y != 5:
                d, (lo, hi) = arm["minus_matched"]["diff"], arm["minus_matched"]["ci"]
                ax.text(106, y, minus(f"{100*d:+.1f} [{100*lo:.1f}, {100*hi:.1f}]"), va="center", ha="right", size=7.0)
        for y, value in zip(pos[4:], (fixed[cohort], fixed[cohort + "_chance"])):
            ax.barh(y, 100*value, height=.50, facecolor="white", edgecolor=MUTED, lw=.7, hatch="//////")
            ax.text(100*value+1, y, f"{100*value:.1f}", va="center", size=7.8)
        ax.text(106, 5, "change [95% CI]", va="center", ha="right", size=7.0, color=MUTED)
        ax.axhline(1.37, color=GRID, lw=.8)
        ax.set(xlim=(0, 106), ylim=(-.6, 5.5), xticks=[0, 20, 40, 60], xlabel="Hit@1 (%)", yticks=[])
        ax.xaxis.set_label_coords(30/106, -.135)
        grid(ax, "x")
        if i == 0:
            names = [r[0] for r in rows] + ["no spectrum", "random order"]
            for y, name in zip(pos, names):
                ax.annotate(name, (0, y), (-5, 0), xycoords=("axes fraction", "data"), textcoords="offset points",
                            ha="right", va="center", size=8.0)
            ax.annotate("right spectrum to", (0, 1), (-5, 1), xycoords="axes fraction", textcoords="offset points",
                        ha="right", va="bottom", size=6.8, color=MUTED)
    save(fig, "fig4_spectrum_swap")


def selective(s):
    fig = plt.figure(figsize=(W, 2.95))
    a = fig.add_axes([.083, .165, .385, .715])
    b = fig.add_axes([.598, .375, .375, .505])
    c = fig.add_axes([.598, .165, .375, .135])
    heading(fig, .012, .988, "A", "Keeping only confident answers")
    heading(fig, .527, .988, "B", "Confidence against accuracy")
    b.plot([0, 100], [0, 100], lw=.9, color=MUTED, ls=(0, (3, 3)))
    b.text(40, 49, "perfect", size=6.8, color=MUTED, rotation=36, ha="center", va="center")
    b.text(97, 12, "below the line:\noverconfident", size=6.8, color=MUTED, ha="right", va="center", linespacing=1.1)
    for k, (dataset, name, color, marker) in enumerate(EXTERNAL):
        r = s[dataset]
        fill = color if dataset == "gnps_fresh" else "white"
        items = sorted(r["accuracy_at_coverage"].items(), key=lambda it: float(it[0]))
        a.plot([float(k)*100 for k, _ in items], [v*100 for _, v in items], color=color, marker=marker, ms=3.9,
               lw=1.1, mfc=fill, label=name)
        bins = r["reliability"]
        b.plot([v["mean_confidence"]*100 for v in bins], [v["hit1"]*100 for v in bins],
               color=color, marker=marker, ms=4.4, lw=1.1, mfc=fill)
        total = sum(v["spectra"] for v in bins)
        c.bar([20*v["bin"] + 5.0 + 5*k for v in bins], [100*v["spectra"]/total for v in bins], width=4.3, color=color)
    half = s["gnps_fresh"]["accuracy_at_coverage"]
    for at in ("0.20", "0.50", "1.00"):
        a.annotate(f"{100*half[at]:.1f}", (100*float(at), 100*half[at]), (4, 6), textcoords="offset points", size=7.4,
                   weight="bold", ha="left" if at != "1.00" else "center")
    a.set(xlim=(0, 107), ylim=(35, 103), xticks=[0, 25, 50, 75, 100], yticks=[40, 60, 80, 100],
          xlabel="Spectra kept, most confident first (%)", ylabel="Hit@1 among those kept (%)")
    b.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 20, 40, 60, 80, 100], yticks=[0, 50, 100], ylabel="Hit@1 (%)")
    b.tick_params(labelbottom=False)
    c.set(xlim=(0, 100), ylim=(0, 45), xticks=[0, 20, 40, 60, 80, 100], yticks=[0, 40], xlabel="Confidence of the first answer (%)",
          ylabel="Spectra (%)")
    c.yaxis.label.set_size(7.0)
    for ax in (b, c):
        ax.yaxis.set_label_coords(-.115, .5)
    for ax, axis in ((a, "both"), (b, "both"), (c, "x")):
        grid(ax, axis)
    a.legend(loc="lower left", bbox_to_anchor=(.0, .0), fontsize=7.6, frameon=True, framealpha=1, edgecolor="none")
    save(fig, "fig6_selective")


def scaling(s, contrasts):
    series = dict(forward_alone="forward", rate_table_only_alone="table", stage1_oof="forward_stage1",
                  rate_table_only_stage1="table_stage1")
    fractions = sorted(s, key=float)
    r = [s[k] for k in sorted(s, key=float)]
    fig = plt.figure(figsize=(W, 2.42))
    x = np.arange(4)
    for j, (fit, base, ylimits, ticks) in enumerate((
            ("forward_alone", "rate_table_only_alone", (23.6, 31.6), [24, 26, 28, 30]),
            ("stage1_oof", "rate_table_only_stage1", (46.3, 50.3), [47, 48, 49, 50]))):
        ax = fig.add_axes([[.083, .588][j], .20, .385, .665])
        heading(fig, [.012, .517][j], .985, "AB"[j], ["Fragment score alone", "With MIST, as in stage 1"][j])
        for field, color, marker, name in ((fit, ORANGE, "o", "learned by the GNN"),
                                           (base, MUTED, "s", "one fixed rate per kind of cut")):
            y = [100 * v[field] for v in r]
            learned = field == fit
            ax.plot(x, y, color=color, marker=marker, ls="-" if learned else "--", ms=4.4, lw=1.3,
                    mfc=color if learned else "white")
            edge = y[:1]                                 # paired interval of the change from the smallest fraction
            for i in (1, 2, 3):
                lo, hi = (y[0] + 100*v for v in contrasts[f"{series[field]}: {float(fractions[i]):g} - {float(fractions[0]):g}"]["ci"])
                ax.vlines(x[i], lo, hi, color=color, lw=1, zorder=1.5)
                edge.append(hi if learned else lo)
            for end in (0, 3):
                ax.annotate(f"{y[end]:.2f}", (x[end], edge[end]), xytext=(0, 5 if learned else -5),
                            textcoords="offset points", ha="center", va="bottom" if learned else "top", size=7.2)
            ax.text(*((2.05, (27.9, 47.72)[j]) if learned else (1.5, (24.55, 46.75)[j])), name, ha="center", va="center",
                    size=7.4, color=color, weight="bold")
        ax.set(xlim=(-.3, 3.3), ylim=ylimits, yticks=ticks, xticks=x,
               xticklabels=[f"{v['training_molecules']:,}" for v in r], xlabel="Training molecules",
               ylabel="Validation Hit@1 (%)")
        ax.tick_params(axis="x", labelsize=7.6)
        grid(ax, "y")
    save(fig, "fig7_scaling")


def ablation(m, t, seeds):
    fig = plt.figure(figsize=(W, 2.2))
    a = fig.add_axes([.178, .205, .225, .61])
    b = fig.add_axes([.705, .205, .175, .61])
    heading(fig, .012, .985, "A", "Fragment score alone")
    heading(fig, .556, .985, "B", "Two-cut minus single-cut in TwinCut")
    cases = [("single cuts", None, "single_bond_forward"),
             ("+ attention", "attention_without_two_bond_minus_single", "attention_without_two_bond"),
             ("+ two-bond cuts", "two_bond_no_attention_minus_single", "two_bond_no_attention"),
             ("+ both", "attention_full_minus_single", "attention_full")]
    for y, (_, k, score) in zip([3, 2, 1, 0], cases):
        a.annotate(f"{100*m[score]:.1f}", (1, y), (36, 0), xycoords=("axes fraction", "data"), textcoords="offset points",
                   size=7.4, va="center")
        if k is None:
            a.plot(0, y, "o", color=ORANGE, mfc="white", ms=4.6, zorder=4)
            continue
        d, ci = m[k]
        a.hlines(y, 100*ci[0], 100*ci[1], color=ORANGE, lw=1.35)
        a.plot(100*d, y, "o", color=ORANGE, ms=4.6)
        a.annotate(minus(f"{100*d:+.2f}"), (1, y), (6, 0), xycoords=("axes fraction", "data"),
                   textcoords="offset points", size=7.4, va="center")
    a.set(yticks=[3, 2, 1, 0], yticklabels=[n for n, *_ in cases], ylim=(-.45, 3.6),
          xlim=(-1.25, 9.35), xticks=[0, 2, 4, 6, 8], xlabel="Change in Hit@1 (points)")
    names = sorted(seeds["summary"]["val_two_bond_gain"]["values"], reverse=True)
    for y, seed in enumerate(names):
        run = seeds["variants"][seed]
        gain = run["val_two_bond_gain"]
        released = seed == "1051"
        b.hlines(y, *(100*np.array(gain["ci"])), color=TEAL, lw=1.35)
        b.plot(100*gain["diff"], y, "o" if released else "D", color=TEAL, mfc=TEAL if released else "white", ms=4.4)
        b.annotate(minus(f"{100*gain['diff']:+.2f}"), (1, y), (6, 0), xycoords=("axes fraction", "data"),
                   textcoords="offset points", size=7.4, va="center", weight="bold" if released else "normal")
        b.annotate(f"{100*run['val_cascade']:.1f}", (1, y), (36, 0), xycoords=("axes fraction", "data"),
                   textcoords="offset points", size=7.4, va="center", weight="bold" if released else "normal")
    for ax in (a, b):
        for off, name in ((6, "change\n"), (36, "Hit@1\n(%)")):
            ax.annotate(name, (1, 1), (off, 2), xycoords="axes fraction", textcoords="offset points", size=6.8,
                        color=MUTED, linespacing=1.0)
    b.set(yticks=range(5), yticklabels=[f"run {s}" + (" (released)" if s == "1051" else "") for s in names],
          ylim=(-.48, 4.48), xlim=(-.25, 4.05), xticks=[0, 1, 2, 3, 4], xlabel="Change in Hit@1 (points)")
    for ax in (a, b):
        ax.axvline(0, color=INK, lw=.9)
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    save(fig, "fig5_forward_ablation")


def case(record):
    """One block per candidate: structure and coloured spectrum above, one column per labelled peak below."""
    height, block = 5.30, 2.52
    fig = plt.figure(figsize=(W, height))

    def axes(x, y, w, h):
        return fig.add_axes([x/W, y/height, w/W, h/height])

    def t(x, y, text, size=7.0, **style):
        return fig.text(x/W, y/height, text, size=size, **style)

    peaks = np.array(record["peaks"])
    cands = [record["candidates"][k] for k in ("target", "rival")]
    # label the peaks above m/z 100 that a piece of the reference matches closely
    shown = [p for p in cands[0]["pieces"] if abs(p["mass_error_sigma"]) <= TIGHT and p["mz"] > 100]
    letters = {p["peak"]: "abcdefgh"[i] for i, p in enumerate(shown)}
    kinds = {"single": "one bond", "bridge": "two bridge bonds", "ring": "two ring bonds"}
    shade = {1: INK, 2: ORANGE}
    for j, (cand, label) in enumerate(zip(cands, ("Reference structure", "Best candidate after stage 1"))):
        low = height - block*(j+1)
        if j:
            fig.add_artist(Line2D([.012, .988], [(low+block-.015)/height]*2, color=GRID, lw=.9, transform=fig.transFigure))
        heading(fig, .012, (low+block-.07)/height, "AB"[j], label)
        molecule(axes(.10, low+1.22, 2.0, .98), cand, crop=True)
        a, _, b = cand["ranks"]
        t(1.10, low+1.05, f"rank {a} after stage 1, rank {b} after stage 2", 7.0, ha="center", color=MUTED)
        spectrum = axes(2.82, low+1.33, 4.10, .86)
        pieces = {p["peak"]: p for p in cand["pieces"]}
        for i, (mz, intensity) in enumerate(peaks):
            p = pieces.get(i)
            color = "#b9c4c9" if p is None else shade[p["cuts"]]
            spectrum.vlines(mz, 0, 100*intensity, color=color, lw=1.3, zorder=2 if p is None else 3)
            if p is not None:
                close = abs(p["mass_error_sigma"]) <= TIGHT
                spectrum.plot(mz, 100*intensity, "o", ms=3.0, color=color, mfc=color if close else "white", mew=.8, zorder=4)
            if i in letters:
                spectrum.annotate(letters[i], (mz, 100*intensity), (0, 4), textcoords="offset points", size=8,
                                  weight="bold", ha="center", va="bottom")
        spectrum.set(xlim=(37, 167), ylim=(0, 128), xticks=[40, 60, 80, 100, 120, 140, 160], yticks=[0, 50, 100])
        spectrum.tick_params(labelsize=7.2)
        spectrum.set_ylabel("Intensity (%)", size=7.6)
        spectrum.set_xlabel(r"$m/z$", size=7.8, labelpad=0)
        grid(spectrum, "y")
        one, two = sum(cand["single_match"]), sum(cand["additional_two_cut_match"])
        near = sum(abs(p["mass_error_sigma"]) <= TIGHT for p in cand["pieces"])
        tight = "all" if near == one+two else f"{near} of them"
        spectrum.text(.012, .97, f"{one+two} of {len(peaks)} peaks matched within 5σ, {tight} within {TIGHT}σ",
                      transform=spectrum.transAxes, size=7.2, va="top")
        for n, (i, letter) in enumerate(letters.items()):
            x, y, w = .10 + 1.725*n, low + .07, 1.66
            t(x+.04, y+.83, letter, 8.0, weight="bold", va="top")
            t(x+.18, y+.825, rf"$m/z$ {peaks[i][0]:.4f}", 6.8, va="top")
            p = pieces.get(i)
            if p is None or abs(p["mass_error_sigma"]) > TIGHT:
                fig.add_artist(FancyBboxPatch(((x+.22)/W, (y+.17)/height), 1.22/W, .46/height, fc="none", ec=UNMATCHED,
                                              lw=.7, ls=(0, (3, 2)), boxstyle="round,pad=0,rounding_size=.008",
                                              transform=fig.transFigure))
                t(x+.83, y+.40, "no piece\nwithin 5σ", 6.8, color=MUTED, ha="center", va="center")
                continue
            molecule(axes(x, y+.085, w, .68), cand["thumb"], p["atoms"], p["cut_bonds"], cand["bonds"], crop=True,
                     halo_lw=18, cut_w=4.0, cut_mask=8, pad=12)
            shift = "0 H" if not p["shift"] else f"{p['shift']:+d} H"
            error = f"{p['mass_error_mda']:+.2f}".replace("+0.00", "0.00")
            t(x+.83, y+.07, minus(f"{kinds[p['route']]}, {shift}, {error} mDa"), 6.5, color=MUTED, ha="center", va="top")
    dots = [Line2D([], [], color=INK, label="matched by a single cut", lw=2.0),
            Line2D([], [], color=ORANGE, label="matched only by a two-bond cut", lw=2.0),
            Line2D([], [], color="#b9c4c9", label="not matched", lw=2.0),
            Line2D([], [], color=INK, marker="o", ls="", ms=3.4, label=f"within {TIGHT}σ"),
            Line2D([], [], color=INK, marker="o", ls="", ms=3.4, mfc="white", mew=.8, label=f"{TIGHT}σ to 5σ")]
    fig.legend(handles=dots, ncol=5, loc="lower center", bbox_to_anchor=(.5, -.012), columnspacing=1.3, fontsize=7.2,
               handletextpad=.5)
    save(fig, "fig8_validation_case")


if __name__ == "__main__":
    tables = read("tables")
    example = read("validation_case")
    method(example)
    accuracy(tables, read("test_fold"), read("revision_checks")["single_cut_stage2"]["test"]["stage1"])
    contrasts(tables, read("fresh_gnps"))
    controls(read("controls"), read("test_fold_controls"), read("review2_checks")["uninformative_fixed_shortlist"])
    selective(read("selective"))
    scaling(read("review_checks")["scaling_refit_rate_table"], read("scaling_intervals")["contrasts"])
    ablation(read("ablations", paths.REFERENCE)["attention_model"], tables, read("seed_robustness"))
    case(example)
    print(f"Wrote eight vector figures and their PNG previews to {paths.FIGURES}")
