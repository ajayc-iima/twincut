"""Table-of-contents graphic (3.25 x 1.75 in) for the Figure 3 query -> paper/figures/toc.pdf and toc.png.

The spectrum, structures and cut come from results/validation_case.json; the fingerprint bits are schematic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, INK, MUTED, ORANGE, TEAL, Circle, molecule, plt, read, save  # noqa: E402

W, H = 3.25, 1.75
record = read("validation_case")
target, rival = record["candidates"]["target"], record["candidates"]["rival"]
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H))
ax.axis("off")


def inset(x, y, w, h):
    return fig.add_axes([x/W, y/H, w/W, h/H])


def arrow(start, end, color):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=7,
                                                shrinkA=0, shrinkB=0))


def text(x, y, label, color=INK, size=6.4, **style):
    ax.text(x, y, label, ha="center", va="center", size=size, color=color, **style)


text(.45, 1.63, "MS/MS spectrum", weight="bold")
for mz, intensity in record["peaks"]:
    x = .08 + .74*(mz-35)/135
    ax.plot([x, x], [.72, .72 + .72*intensity], color=INK, lw=1.1, solid_capstyle="butt")
ax.plot([.06, .84], [.72, .72], color=MUTED, lw=.8)
text(.45, .62, r"$m/z$", MUTED)
text(.45, .33, "+ candidates of\nthe same formula", MUTED, 6.0, linespacing=1.15)
arrow((.90, 1.10), (1.12, 1.27), BLUE)
arrow((.90, .94), (1.12, .72), ORANGE)

text(1.63, 1.63, "fingerprint", BLUE, 6.8, weight="bold")
for row, bits in enumerate(("10110101", "10100111")):
    for k, bit in enumerate(bits):
        ax.add_patch(Circle((1.245 + .11*k, 1.42 - .16*row), .042, fc=BLUE if bit == "1" else "white", ec=BLUE, lw=.7))
piece = next(p for p in target["pieces"] if abs(p["mass_error_sigma"]) < 1 and p["cuts"] == 2 and p["mz"] > 130)
molecule(inset(1.16, .32, .94, .62), target["thumb"], piece["atoms"], piece["cut_bonds"], target["bonds"], crop=True,
         halo_lw=18, cut_w=4.5, cut_mask=8, pad=12)
text(1.63, .20, "one- and two-bond cuts", ORANGE, 6.4, weight="bold")

arrow((2.14, 1.27), (2.36, 1.10), BLUE)
arrow((2.14, .72), (2.36, .94), ORANGE)
text(2.78, 1.63, "TwinCut ranking", TEAL, 6.8, weight="bold")
for rank, cand, y, color in ((1, target, .95, TEAL), (2, rival, .25, MUTED)):
    ax.add_patch(Circle((2.47, y+.47), .085, fc=color, ec="none"))
    text(2.47, y+.465, str(rank), "white", 6.4, weight="bold")
    molecule(inset(2.56, y, .66, .56), cand["thumb"], crop=True)
save(fig, "toc")
