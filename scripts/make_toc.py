"""Table-of-contents graphic (3.25 x 1.75 in, schematic; no data) -> paper/figures/toc.pdf and toc.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, INK, MUTED, ORANGE, PALE, PEACH, plt, FancyBboxPatch, save  # noqa: E402

fig = plt.figure(figsize=(3.25, 1.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 3.25), ylim=(0, 1.75))
ax.axis("off")


def box(x, y, w, h, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05", fc=face, ec=edge, lw=.9))


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.9, shrinkA=0, shrinkB=0))


# measured spectrum
ax.text(.46, 1.60, "MS/MS spectrum", ha="center", va="center", size=6, weight="bold", color=INK)
for x, h in ((.14, .22), (.24, .48), (.33, .15), (.43, .70), (.53, .32), (.61, .55), (.71, .18)):
    ax.plot([x, x], [.62, .62 + h], color=INK, lw=1.3, solid_capstyle="butt")
ax.plot([.08, .78], [.62, .62], color=MUTED, lw=.8)
ax.text(.43, .52, "m/z", ha="center", va="center", size=6, color=MUTED, style="italic")
ax.text(.43, .26, "+ same-formula\ncandidates", ha="center", va="center", size=6, color=INK, linespacing=1.15)
# two experts
box(1.06, 1.00, .98, .50, PALE, BLUE)
ax.text(1.55, 1.25, "Fingerprint\nsimilarity", ha="center", va="center", size=6.5, color=BLUE, weight="bold", linespacing=1.15)
box(1.06, .28, .98, .50, PEACH, ORANGE)
ax.text(1.55, .53, "Fragment masses\n(1–2 bond cuts)", ha="center", va="center", size=6, color=ORANGE, weight="bold", linespacing=1.15)
arrow(.84, .98, 1.03, 1.18)
arrow(.84, .80, 1.03, .60)
arrow(2.07, 1.20, 2.27, 1.02)
arrow(2.07, .58, 2.27, .76)
# ranked list
ax.text(2.74, 1.60, "Ranked structures", ha="center", va="center", size=6, weight="bold", color=INK)
for i, w in enumerate((.66, .44, .33, .24, .16)):
    y = 1.28 - .22 * i
    ax.text(2.40, y, str(i + 1), ha="center", va="center", size=6, color=INK)
    ax.barh(y, w, left=2.50, height=.12, color=ORANGE if i == 0 else "#b3bec4")
ax.text(2.74, .16, "TwinCut", ha="center", va="center", size=8, weight="bold", color=INK)
save(fig, "toc")
