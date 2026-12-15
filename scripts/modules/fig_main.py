r"""Generate the manuscript figures and the square graphical abstract.

Style invariants:
  - No in-plot subplot titles (descriptions belong in LaTeX captions).
  - Bold, punctuated panel tags outside axes.
  - Native widths matched to \textwidth (6.80 in) with a 7.0 pt source text floor.
  - Consistent Okabe-Ito semantic color palette across all figures.
  - Vector PDF (fonttype 42) and 300-DPI PNG, plus SVG for the two schematics.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from matplotlib.axis import Axis
from matplotlib.text import Text
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy.stats import pearsonr, t
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO = Path(__file__).resolve().parents[2]
RES = Path(os.environ.get("SALVAGE_RESULTS", REPO / "results"))
FIG_DIR = Path(os.environ.get("FIG_DIR", REPO / "figures"))

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURP = "#CC79A7"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_LIGHT = "#E5E7EB"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.4,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    }
)


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel(fig, left, top, right, bottom):
    """Position the data rectangle in inches from the page's top-left corner."""
    w, h = fig.get_size_inches()
    ax = fig.add_axes([left / w, 1 - bottom / h, (right - left) / w, (bottom - top) / h])
    ax.tick_params(labelsize=7, pad=2.5, length=3)
    despine(ax)
    return ax


def add_panel_label(ax, label, left, top):
    fig = ax.figure
    fig.text(left / fig.get_figwidth(), 1 - top / fig.get_figheight(), f"{label}.",
            transform=fig.transFigure, fontsize=11, fontweight="bold", va="top", color="#111111")


def above(ax, ncol, *, x=0.5, y=1.035, fontsize=7.0, **kwargs):
    return ax.legend(loc="lower center", bbox_to_anchor=(x, y), ncol=ncol,
                     frameon=False, fontsize=fontsize, borderaxespad=0, borderpad=0.15,
                     labelspacing=0.38, handlelength=1.15, handletextpad=0.35,
                     columnspacing=0.85, **kwargs)


def ols_band(ax, x, y):
    """Pointwise 95% Student-t confidence band for the fitted mean."""
    x, y = np.asarray(x), np.asarray(y)
    grid = np.linspace(x.min(), x.max(), 150)
    slope, intercept = np.polyfit(x, y, 1)
    fit = intercept + slope * grid
    sse = np.sum((y - intercept - slope * x) ** 2)
    leverage = 1 / len(x) + (grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
    half_width = t.ppf(0.975, len(x) - 2) * np.sqrt(sse / (len(x) - 2) * leverage)
    ax.fill_between(grid, fit - half_width, fit + half_width, color=C_SKY, alpha=0.18, lw=0, zorder=0)
    ax.plot(grid, fit, color=INK, lw=1.0, zorder=1)


def scientific_p(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return mantissa + "×10" + str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def read_table(directory, filename):
    return pd.read_csv(RES / directory / filename, sep="\t" if filename.endswith(".tsv") else ",")


E1 = "exp1_concentration_decoupling"
E2 = "exp2_monte_degradative_flux"
E3 = "exp3_inflammatory_routing"
E4 = "exp4_hap1_gatekeepers"
E5 = "exp5_persistence_prediction"
E6 = "exp6_referee_falsifications"
E7 = "exp7_distributional_sensing"
E8 = "exp8_immunity_bridge"
E9 = "exp9_post_meeting"
COHORTS = ["ITO57T", "ITO58M", "ITO66T", "UWB1.289"]
CARD = dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.6)


def page_text(fig, x, y, text, **kw):
    """Place a page label in inches from the top-left corner."""
    return fig.text(x / fig.get_figwidth(), 1 - y / fig.get_figheight(), text,
                    fontsize=kw.pop("fontsize", 7), va=kw.pop("va", "center"), **kw)


def check_layout(fig, stem):
    """Measure rendered labels, including tick labels, legends and inset axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def drawn_text(artist):
        if not artist.get_visible():
            return
        if isinstance(artist, Text):
            if artist.get_text().strip():
                yield artist
            return
        if isinstance(artist, Axis):
            if artist.axes.axison:
                # Locators can retain unused ticks outside the current view.
                for tick in artist._update_ticks():
                    yield from drawn_text(tick)
                yield from drawn_text(artist.label)
                yield from drawn_text(artist.offsetText)
            return
        for child in artist.get_children():
            yield from drawn_text(child)

    labels = []
    errors = []
    for label in drawn_text(fig):
        # An annotation's leader may span other labels. Measure the text itself.
        box = Text.get_window_extent(label, renderer).transformed(fig.transFigure.inverted())
        name = label.get_text().replace("\n", " / ")
        if label.get_fontsize() < 7:
            errors.append(f"undersized {name!r}: {label.get_fontsize()} pt")
        if not (0 <= box.x0 <= box.x1 <= 1 and 0 <= box.y0 <= box.y1 <= 1):
            errors.append(f"outside page {name!r}: {box.extents.round(4)}")
        for other, bounds in labels:
            if box.fully_overlaps(bounds):
                errors.append(f"overlap {other!r} and {name!r}")
        labels.append((name, box))
    if errors:
        raise ValueError(stem + "\n" + "\n".join(errors))
    print(f"{stem}: {len(labels)} labels checked")


def save_fig(fig: plt.Figure, stem: str, *, svg: bool = False, tight: bool = False) -> None:
    check_layout(fig, stem)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "pad_inches": 0.04} if tight else {"bbox_inches": fig.bbox_inches}
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None}, **kw)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, **kw)
    if svg:
        with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "presentation-state"}):
            fig.savefig(FIG_DIR / f"{stem}.svg", metadata={"Date": None}, **kw)
    plt.close(fig)


# Schematic coordinates run from left to right and from cytosol down to the surface.
INK = "#193346"
MUTED = "#506675"
MEMBRANE = "#85A1A6"
LUMEN = "#EAF5F7"
BLUE_INK = "#175A78"
COPPER = "#AB4D19"
TEAL = "#167767"
GOLD = "#E3A52C"
PEPTIDE = "#D87A34"
LOCUS_COLORS = ("#468CB4", "#D97736", "#43A089")


class VectorArt:
    """Vector drawing in local biological coordinates, with print-scaled strokes and a 7.0 pt text floor."""

    def __init__(self, ax, transform=None, pt=None):
        self.ax = ax
        self.transform = ax.transData if transform is None else transform
        width_in = ax.get_position().width * ax.figure.get_figwidth()
        self.pt = width_in * 72 / 120 if pt is None else pt

    def at(self, x, y, scale=1, angle=0):
        local = Affine2D().scale(scale).rotate_deg(angle).translate(x, y)
        return VectorArt(self.ax, local + self.transform, self.pt)

    def line(self, points, color=INK, width=0.28, dashed=False):
        x, y = zip(*points)
        self.ax.plot(
            x,
            y,
            transform=self.transform,
            color=color,
            lw=width * self.pt,
            ls=(0, (2.1, 2.4)) if dashed else "-",
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )

    def curve(self, start, segments, fill="none", edge=INK, width=0.28, closed=False):
        points = [start, *segments]
        codes = [MplPath.MOVETO] + [MplPath.CURVE4] * len(segments)
        if closed:
            points.append(start)
            codes.append(MplPath.CLOSEPOLY)
        patch = mpatches.PathPatch(
            MplPath(points, codes),
            transform=self.transform,
            fc=fill,
            ec=edge,
            lw=width * self.pt,
            zorder=2,
            capstyle="round",
            joinstyle="round",
        )
        self.ax.add_patch(patch)

    def oval(self, x, y, w, h, fill, edge="none", width=0.28, angle=0):
        self.ax.add_patch(
            mpatches.Ellipse(
                (x, y),
                w,
                h,
                angle=angle,
                transform=self.transform,
                fc=fill,
                ec=edge,
                lw=width * self.pt,
                zorder=2,
            )
        )

    def arrow(self, start, end, color=MUTED, bend=0, dashed=False):
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                start,
                end,
                transform=self.transform,
                arrowstyle="-|>",
                connectionstyle=f"arc3,rad={bend}",
                mutation_scale=1.95 * self.pt,
                lw=0.29 * self.pt,
                ls=(0, (2, 2.5)) if dashed else "-",
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    def label(self, x, y, text, size=2.65, color=INK, bold=False, align="center"):
        fs = max(7.0, size * self.pt)
        self.ax.text(
            x,
            y,
            text,
            transform=self.transform,
            ha=align,
            va="center",
            fontsize=fs,
            color=color,
            weight="bold" if bold else "normal",
            zorder=3,
        )


def peptide(art, points, anchors=(), color=PEPTIDE, diameter=0.92):
    art.line(points, color, 0.25)
    for i, (x, y) in enumerate(points):
        art.oval(x, y, diameter, diameter, GOLD if i in anchors else color, "#825426" if i in anchors else "white", 0.09)


def folded_protein(art):
    art.curve(
        (-3.8, 0.6),
        [
            (-5.5, -1.8), (-2.4, -4.5), (-0.7, -3.2),
            (1.8, -5.1), (4.6, -2.4), (3.7, -0.9),
            (5.9, 1.1), (3.6, 4.2), (1.5, 3.3),
            (0.5, 5.3), (-2.6, 4.3), (-2.7, 2.8),
            (-4.4, 3.3), (-5.4, 1.6), (-3.8, 0.6),
        ],
        "#DDE5E8",
        "#94A5AD",
        closed=True,
    )
    art.curve((-3, 0.4), [(-1.7, -2.1), (0.2, -2.6), (0.5, -0.7), (0.9, 1.2), (2.7, 1.4), (3.1, -0.3)], edge="#A6B6BD")


def split_siblings(art):
    art.line([(0, 0), (3.5, 0)], "#91A1A9", dashed=True)
    art.line([(1.1, 0.8), (2.2, -0.8)], "#71858F", 0.36)
    for sign, color in [(-1, BLUE_INK), (1, COPPER)]:
        art.arrow((3.7, 0), (7.7, 2.9 * sign), color)
        peptide(art, [(8.8 + j * 0.83, 3.1 * sign + 0.22 * np.sin(j)) for j in range(4)], color=color, diameter=0.79)


def ubiquitin_substrate(art):
    art.curve(
        (-7.9, 2.7),
        [
            (-6.8, 1), (-6.2, 2.8), (-5.4, 1.6), (-4, -0.8), (-6.3, -1.5), (-6.1, 0.3),
            (-5.8, 2), (-2.9, 0.3), (-1.3, 0.6), (0.3, 0.9), (1.4, 4), (2.5, 2.2),
            (3.6, 0.5), (5.3, 1.2), (8.3, 1.1),
        ],
        edge=BLUE_INK,
        width=0.59,
    )
    art.line([(-1.3, 0.5), (-2.8, -1.7), (-4.8, -3.2)], "#AA7313", 0.39)
    for x, y in [(-2.8, -1.7), (-4.8, -3.2)]:
        art.oval(x, y, 2.4, 2.2, "#F6C451", "#AE751D", width=0.23, angle=-28)


def immunoproteasome(art):
    edge = "#275B70"
    for x, fill, radius in [(3.2, "#A2CADA", 3.15), (1.0, "#5294A8", 3.7), (-1.2, "#629EB2", 3.7), (-3.4, "#BBDCE3", 3.15)]:
        art.curve(
            (x, -radius),
            [
                (x + 0.7, -radius - 0.3), (x + 1.6, -radius - 0.2), (x + 2.1, -radius + 0.1),
                (x + 3.65, -radius + 0.2), (x + 3.65, radius - 0.2), (x + 2.1, radius),
                (x + 1.5, radius + 0.2), (x + 0.8, radius + 0.2), (x, radius),
                (x - 1.6, radius - 0.1), (x - 1.6, -radius + 0.1), (x, -radius),
            ],
            fill,
            edge,
            closed=True,
        )
        for dy in (-0.44, 0.47):
            art.line([(x + 1.05, dy * radius), (x + 2.55, dy * radius)], edge, 0.16)
    art.oval(-3.5, 0, 2.65, 6.1, "#D7EAF0", edge, 0.25)
    for theta in np.linspace(0, 2 * np.pi, 7, endpoint=False):
        art.oval(-3.5 + 0.88 * np.cos(theta), 2.19 * np.sin(theta), 0.59, 1.04, "#90B9C6", edge, 0.10)
    art.oval(-3.65, 0, 1.25, 3.0, "#254D60")
    art.line([(-6.1, 0.6), (-3.8, 0.15)], BLUE_INK, 0.47)


def lipid_bilayer(art, midline, thickness):
    points = np.array(midline)
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    offset = normal * thickness / 2
    leaflets = np.vstack((points - offset, (points + offset)[::-1]))
    art.ax.add_patch(mpatches.Polygon(leaflets, transform=art.transform, closed=True, fc="#DBE7E5", ec="none", zorder=2))
    for side in (-1, 1):
        art.line(points + side * offset, "#9AB4B5", 0.16)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    for d in np.arange(0.65, distance[-1] - 0.3, 1.53):
        i = np.searchsorted(distance, d) - 1
        fraction = (d - distance[i]) / (distance[i + 1] - distance[i])
        center = points[i] + fraction * (points[i + 1] - points[i])
        for side in (-1, 1):
            head = center + side * offset[i]
            tail = center + side * 0.07 * normal[i]
            for fork in (-0.23, 0.23):
                art.line([head, tail + fork * tangent[i]], "#8DABA8", 0.12)
            art.oval(*head, 0.52, 0.52, "#9DBBBC", "#708F94", 0.09)


def membrane_pore(art, leader=False):
    edge = "#65516F" if leader else BLUE_INK
    colors = ("#C4AEC5", "#AE93B1") if leader else ("#8BBACC", "#67A1B9")
    art.oval(0, 0, 6.6, 4, "white")
    for sign, fill in zip((-1, 1), colors):
        outline = [
            (-1.9, -2.1), (-0.6, -2.9), (0.1, -1.9),
            (0.8, -1.0), (-0.4, 0.8), (0.45, 2.1),
            (0.1, 3.0), (-1.8, 3.0), (-2.3, 2.0),
            (-3.1, 1.0), (-2.2, 0), (-2.7, -0.9),
        ]
        art.curve((sign * 2.7, -0.9), [(-sign * x, y) for x, y in outline], fill, edge, 0.29, closed=True)
        art.line([(sign * 1.7, -1.55), (sign * 1.35, 0), (sign * 1.65, 1.7)], "#F4F9FA", 0.23)
        if not leader:
            art.oval(sign * 2.5, -2.75, 3.05, 2.3, fill, edge, 0.26, angle=sign * 23)


def ribosome(art):
    art.curve(
        (-3.0, 0.9),
        [
            (-5.3, -0.6), (-3.6, -3.1), (-1.6, -3.0),
            (-0.7, -4.8), (2.6, -4.3), (3.0, -2.0),
            (5.1, -0.8), (3.9, 1.3), (2.3, 1.45),
            (0.4, 1.9), (-1.2, 0.9), (-3.0, 0.9),
        ],
        "#D7C9DA",
        "#785F7C",
        closed=True,
    )
    art.curve((-2.85, -0.7), [(-2.1, -2.05), (-1.45, -1.25), (-1.6, -0.65), (-1.75, 0.0), (-0.6, 0.35), (0.0, -0.5)], edge="#A794AB", width=0.19)
    art.curve((-0.2, -2.1), [(0.8, -2.75), (1.9, -2.15), (1.83, -1.35)], edge="#EFE6F0", width=0.25)
    art.oval(0, 2.1, 5.8, 2.1, "#BDA7C1", "#785F7C", 0.23)
    art.curve((-5.9, 1.0), [(-2.4, 2.1), (1.2, -0.2), (5.7, 1.4)], edge="#785F7C", width=0.3)


def scissors(art, color=TEAL):
    for sign in (-1, 1):
        art.oval(-2.15, 1.26 * sign, 2.65, 1.77, "white", color, 0.43, angle=-sign * 24)
        art.line([(-1.13, sign * 0.85), (0.55, 0), (3.55, -sign * 1.65)], color, 0.46)
    art.oval(0.55, 0, 0.90, 0.90, "#F5C25A", color, 0.19)


def pmhc(art, fill):
    art.line([(0.1, -1.15), (0.2, 2.5), (-0.4, 3.8)], BLUE_INK, 0.55)
    art.oval(0.55, 3.0, 2.65, 3.35, fill, INK, 0.25, angle=-20)
    art.oval(-1.6, 3.35, 2.25, 2.03, "#CADDE4", BLUE_INK, 0.22, angle=22)
    art.curve((0.15, 2.25), [(0.65, 2.2), (1.38, 2.75), (1.36, 3.32)], edge="#F3F7F8", width=0.18)
    art.curve((-2.25, 3.4), [(-2.24, 3.0), (-1.7, 2.8), (-1.4, 2.94)], edge="white", width=0.15)
    art.curve(
        (-3.65, 4.15),
        [
            (-3.75, 3.05), (-2.65, 3.25), (-2.1, 3.8),
            (-1.1, 4.65), (1.1, 4.8), (2.3, 4.0),
            (3.5, 3.08), (4.05, 3.52), (3.7, 4.85),
            (3.22, 6.12), (2.6, 6.10), (2.23, 5.45),
            (0.65, 5.94), (-1.7, 5.7), (-2.22, 5.17),
            (-2.9, 6.20), (-3.72, 5.60), (-3.65, 4.15),
        ],
        fill,
        INK,
        0.23,
        closed=True,
    )
    peptide(art, [(x, 5.5 + 0.54 * np.cos(x * 0.53)) for x in np.linspace(-3.43, 3.43, 9)], anchors=(1, 8), color="#924A30", diameter=0.77)


def loading_complex(art):
    pmhc(art, LOCUS_COLORS[0])
    art.curve(
        (3.5, -0.9),
        [
            (4.5, 0.4), (3.65, 2.75), (4.3, 3.4),
            (5.8, 4.9), (5.5, 6.8), (3.35, 7.0),
            (1.5, 7.35), (0.6, 6.6), (1.7, 6.55),
            (4.0, 6.6), (4.4, 5.3), (3.1, 4.1),
            (2.25, 2.95), (3.55, 1.9), (2.5, -0.65),
        ],
        "#88C0AE",
        TEAL,
        closed=True,
    )


def stromal_cell(art):
    art.curve(
        (-6.5, 2.25),
        [
            (-4.1, 1.55), (-3.0, -2.35), (0.05, -2.2),
            (2.05, -2.28), (3.15, -0.65), (6.65, -1.85),
            (4.25, -0.18), (3.1, 0.1), (1.19, 1.45),
            (-1.6, 3.55), (-2.5, 1.25), (-6.5, 2.25),
        ],
        "#DBE3E7",
        "#91A3AC",
        width=0.24,
        closed=True,
    )
    art.oval(0.15, -0.1, 3.35, 1.7, "#A7B9C2", angle=-21)
    art.curve((-4.8, 1.6), [(-3.1, 1.2), (-2.5, 0.2), (-1.7, -0.45)], edge="#A7B9C2", width=0.18)


def processing_section(art, abstract=False):
    def er_roof(x):
        return 27.2 + 0.95 * np.cos((x - 12) / 19) - 1.7 * np.exp(-((x - 108) / 10) ** 2)

    def er_floor(x):
        return 44.7 + 1.4 * np.sin((x - 3) / 22) - 1.9 * np.exp(-((x - 93) / 9) ** 2)

    def surface(x):
        return 51.0 + 1.2 * np.sin((x - 5) / 25) - 0.00063 * (x - 40) ** 2

    xs = np.linspace(0, 120, 241)
    surface_points = list(zip(xs, surface(xs)))
    art.ax.fill_between(xs, 0, surface(xs), transform=art.transform, fc="#FDFCF9", lw=0, zorder=1)
    xs = np.linspace(8, 120, 181)
    top = er_roof(xs)
    bottom = er_floor(xs) - 5.4 / (1 + np.exp(-(xs - 113) / 1.9))
    middle, radius = (top[0] + bottom[0]) / 2, (bottom[0] - top[0]) / 2
    t = np.linspace(-np.pi / 2, np.pi / 2, 45)[1:-1]
    left_cap = list(zip(8 - 5.55 * np.cos(t) - 1.8 * np.cos(t) * np.sin(t), middle - radius * np.sin(t)))
    contour = [*zip(xs[::-1], bottom[::-1]), *left_cap, *zip(xs, top)]
    art.ax.add_patch(mpatches.Polygon(contour, transform=art.transform, closed=True, fc=LUMEN, ec="none", zorder=2))
    lipid_bilayer(art, contour, thickness=1.29)
    lipid_bilayer(art, surface_points, thickness=1.7)

    if abstract:
        art.label(1.5, 2.0, "Cytosol", 2.65, MUTED, True, "left")
        art.label(14.0, 6.9, "Bulk protein", 2.65, bold=True)
    for x, y, s in [(6.8, 14.0, 0.67), (10.3, 11.1, 0.64), (13.3, 14.7, 0.65)]:
        folded_protein(art.at(x, y, s, (x - 10) * 13))
    split_siblings(art.at(16.9, 13.1, 0.84))
    r2_max = json.loads((RES / E1 / "summary.json").read_text())["perturbation_r2_max"]
    protein = "Parent" if abstract else "Mature protein"
    limit = rf"$R^2 \leq {100 * r2_max:.1f}\%$"
    art.label(15.2, 20.5, f"{protein} {limit}" if abstract else f"{protein} (R² ≤ {r2_max:.1%})",
              2.50 if abstract else 2.55)
    if not abstract:
        split = same_allele_splits().loc[["ITO57T", "UWB1.289"], "frac_pairs_same_allele_gt2x"]
        art.label(16.1, 24.4, f"Same-allele >2× split ({100*split.min():.0f}–{split.max():.0%})",
                  1.8, MUTED)
    if abstract:
        art.label(17.0, 24.4, "Sibling split 27–67%", 2.45, MUTED)
        art.label(36.3, 6.85, "K-ε-GG Ub", 2.57, bold=True)
    else:
        art.label(43.2, 6.8, "Ub-tagged substrate", 2.25, BLUE_INK, True)
    ubiquitin_substrate(art.at(43.8, 12.9, 1))
    immunoproteasome(art.at(55.8, 13.85, 1.13))
    art.label(56.0 if abstract else 56.0, 3.3, "20S immunoproteasome" if abstract else "Immunoproteasome", 2.55 if abstract else 2.35, bold=True)
    if abstract:
        art.label(50.8, 20.9, r"IFN-γ  β1i/β2i/β5i", 2.50, BLUE_INK)
    for x, y in [(65, 13.8), (69.2, 15.1)]:
        peptide(art, [(x + j * 0.76, y + 0.23 * np.sin(j)) for j in range(4)])
    art.arrow((72.1, 16.5), (73.15, 21.7), BLUE_INK, bend=-0.18)
    art.label(99.5 if abstract else 101.5, 4.2, "Signal bypass" if abstract else "Sec61 signal bypass", 2.55 if abstract else 2.30, bold=True)
    span = read_table(E8, "hap1_exact_signal_span_cleavage_audit.tsv").set_index(["knockout", "span_category"])
    tap2 = span.loc[("TAP2", "1_Strictly_Inside_Cleaved_FT_SIGNAL")]
    retention = f"{tap2.retention_n2_of_3:.0%}"
    sec_label = (f"{retention} signal span kept" if abstract else
                 f"{int(tap2.n_surviving_n2)}/{int(tap2.n_baseline_peptides)} ({retention}) in TAP2-KO")
    art.label(99.5 if abstract else 101.5, 9.6, sec_label, 2.45 if abstract else 2.25, COPPER)
    if abstract:
        art.label(99.5, 13.8, "in TAP2-KO", 2.40, COPPER)
    if not abstract:
        art.line([(98.1, 11.8), (94.8, 15.0), (94.8, 29.1), (97.8, 31.5)], COPPER, 0.13)
    ribosome(art.at(102.2, 20.6, 0.91))

    tap_x, sec_x = 73.2, 102.2
    membrane_pore(art.at(tap_x, er_roof(tap_x)))
    membrane_pore(art.at(sec_x, er_roof(sec_x), 0.92), leader=True)
    art.label(81.5, 21.0, "TAP1/2", 2.55, BLUE_INK, True)
    art.label(112.4 if abstract else 111.8, 21.7, "Sec61", 2.55, "#705776", True)
    art.curve((102.4, 22.5), [(101.8, 24.8), (102, 27.0), (102.2, 28.7), (102.7, 31.0), (100.0, 32.6), (97.8, 31.5)], edge=COPPER, width=0.51)
    peptide(art, [(tap_x + 0.18 * np.cos(y), y) for y in np.linspace(26.2, 30.8, 5)])
    art.arrow((72.6, 31.9), (62.2, 34.7), BLUE_INK, bend=-0.15)
    art.arrow((96.1, 32.1), (78.0, 34.7), COPPER, bend=-0.18, dashed=not abstract)
    art.label(103.0, 38.3, "ER lumen", 2.55, MUTED, True)

    peptide(art, [(58.0 + j * 0.78, 34.0 + 0.17 * np.cos(j)) for j in range(5)])
    peptide(art, [(55.0, 31.9), (55.7, 32.1)])
    scissors(art.at(54.45, 33.65, 0.89, -20))
    art.label(55.8, 39.2, "ERAP1", 2.55, bold=True)
    if abstract:
        art.label(55.8, 43.0, r"Length $r = -0.75$", 2.45, TEAL)
    art.arrow((46.8, 34.6), (33, 34.5), BLUE_INK)
    loading_complex(art.at(23, er_roof(23), 1.03))
    art.label(23.0, 39.0, "PLC / tapasin", 2.55, bold=True)
    if abstract:
        art.label(23.0, 42.8, "P2 / P9 anchors", 2.45, MUTED)

    art.arrow((26.3, er_floor(26.3) + 0.45), (25, surface(25) - 1.6), BLUE_INK, bend=0.23)
    if abstract:
        art.label(68.2, 48.25, "Plasma membrane", 2.40, MUTED)
    for x, locus in [(7.9, 0), (19.4, 1), (28.0, 1), (39.4, 2)]:
        pmhc(art.at(x, surface(x), 1.03), LOCUS_COLORS[locus])
    for x, name, ink in [(7.5 if abstract else 4.8, "HLA-A", INK if abstract else BLUE_INK), (23.5 if abstract else 22.8, "HLA-B ↑" if abstract else "HLA-B", COPPER), (39.2 if abstract else 39.4, "HLA-C", INK if abstract else TEAL)]:
        art.label(x, 63.8, name, 2.55 if abstract else 2.38, ink, True)


def biopsy_admixture(art):
    for x, y, r in [(-5.3, 0.7, 1.6), (-3.1, -1.4, 1.8), (-2.25, 1.65, 1.6), (-0.15, -0.1, 1.9), (1.7, -2.0, 1.3)]:
        cell = art.at(x, y, r)
        cell.curve(
            (-0.93, -0.20),
            [
                (-1.13, -0.84), (-0.48, -1.02), (0.1, -0.96),
                (0.68, -1.08), (1.04, -0.55), (1, 0.15),
                (1, 0.76), (0.34, 0.90), (-0.29, 0.86),
                (-0.95, 0.82), (-1.12, 0.24), (-0.93, -0.20),
            ],
            "#E9EFF1",
            "#A4B6BD",
            width=0.17,
            closed=True,
        )
        cell.oval(-0.02, 0.04, 0.81, 0.71, "#A3B8BF")
    for x, y, s in [(3.65, 1.05, 0.68), (0.35, -3.55, 0.53), (-1.2, 3.55, 0.48)]:
        stromal_cell(art.at(x, y, s))


def draw_fig1_section(ax):
    ax.set(xlim=(0, 120), ylim=(70, 0))
    ax.axis("off")
    art = VectorArt(ax)
    processing_section(art, abstract=False)

    # Visual Inverse Encoding Pipeline: Eluted 9-mer peptide MS distribution pi_s -> binary one-hot Phi -> q_s -> Paired Delta q
    art.arrow((42.4, 57.2), (45.6, 57.2), BLUE_INK)

    # 1. Neutral multi-peptide MS distribution pi_s (many distinct 9-mer sequences summing to 1, NOT 3 HLA buckets)
    px0, py_base, pw, ph = 46.6, 62.6, 10.0, 10.6
    art.line([(px0, py_base), (px0 + pw, py_base)], INK, 0.22)
    art.line([(px0, py_base), (px0, py_base - ph)], INK, 0.18)
    peak_heights = [0.34, 0.88, 0.22, 0.64, 0.45, 0.96, 0.28, 0.52, 0.74, 0.19, 0.41, 0.60]
    for ki, h_rel in enumerate(peak_heights):
        bx = px0 + 0.45 + ki * (pw - 0.9) / len(peak_heights)
        bh = h_rel * (ph - 1.2)
        art.ax.add_patch(
            mpatches.Rectangle(
                (bx, py_base - bh),
                0.48,
                bh,
                transform=art.transform,
                fc="#475569",
                ec="none",
                zorder=2,
            )
        )
    art.label(px0 + pw / 2, 64.8, "Peptide shares", 1.85, INK, True)
    art.label(px0 + pw / 2, 68.0, "πₛ (Σ=1)", 1.85, MUTED)

    art.arrow((57.4, 57.2), (60.4, 57.2), MUTED)

    # 2. Compact visual one-hot indicator matrix Phi (positions P1..P9 x amino acids)
    gx0, gy0, gw, gh = 61.3, 52.0, 12.2, 10.6
    art.ax.add_patch(mpatches.Rectangle((gx0, gy0), gw, gh, transform=art.transform, fc="#F8FAFC", ec="#64748B", lw=0.22 * art.pt, zorder=2))
    n_c, n_r = 9, 6
    cw, ch = gw / n_c, gh / n_r
    hot_cells = {(0, 1), (1, 4), (2, 2), (3, 0), (4, 3), (5, 2), (6, 5), (7, 1), (8, 4)}
    for ci in range(n_c):
        for ri in range(n_r):
            fc = (COPPER if ci in (1, 8) else BLUE_INK) if (ci, ri) in hot_cells else "none"
            art.ax.add_patch(
                mpatches.Rectangle(
                    (gx0 + ci * cw, gy0 + ri * ch),
                    cw,
                    ch,
                    transform=art.transform,
                    fc=fc,
                    ec="#CBD5E1",
                    lw=0.07 * art.pt,
                    zorder=3,
                )
            )
    art.label(gx0 + gw / 2+0.8, 65.8, "9-mer motif\ngrid Φ", 1.82, INK, True)

    art.arrow((74.4, 57.2), (77.1, 57.2), BLUE_INK)

    # 3. Motif summary q_s = Phi pi_s and Paired shift Delta q_c = q_1 - q_0
    box_x, box_y, box_w, box_h = 77.6, 51.6, 18.9, 11.4
    art.ax.add_patch(
        mpatches.FancyBboxPatch(
            (box_x, box_y),
            box_w,
            box_h,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            transform=art.transform,
            fc="#EFF6FF",
            ec=BLUE_INK,
            lw=0.24 * art.pt,
            zorder=2,
        )
    )
    art.label(box_x + box_w / 2, 54.9, "Profile qₛ = Φπₛ", 1.92, INK, True)
    art.label(box_x + 0.8, 59.9, "Paired shift", 1.82, BLUE_INK, True, "left")
    art.label(box_x + box_w - 0.6, 59.9, r"$\Delta q_c$", 2.68, BLUE_INK, align="right")

    # 4. Contrasting unpaired tumor biopsy on far right
    biopsy_admixture(art.at(109.2, 56.2, 0.70))
    art.line([(97.6, 51.9), (97.6, 69.3)], "#8B9CA6", 0.22, dashed=True)
    art.label(109.2, 63.5, "Unpaired biopsy", 2.05, INK, True)
    art.label(109.2, 67.2, "Stromal admixture", 1.95, MUTED)


def perturbation_inputs(art):
    receptor = art.at(8.6, 15.3)
    for s in (-1, 1):
        receptor.curve((1.2 * s, 4.0), [(s * 1.2, 2.6), (s * 1.5, 0), (s * 1.6, -0.5), (s * 3.0, -0.8), (s * 3.2, -1.8), (s * 2.6, -2.6)], edge=BLUE_INK, width=0.59)
        receptor.oval(s * 1.9, -1.7, 1.25, 2.25, "#A7CDDD", BLUE_INK, width=0.24, angle=s * 23)
        receptor.oval(s * 0.75, -3.05, 2.0, 1.7, "#66A399", TEAL, width=0.22)
    receptor.line([(-4, 1.25), (4, 1.25)], MEMBRANE, 0.22)
    receptor.line([(-4, 1.85), (4, 1.85)], MEMBRANE, 0.22)
    kinase = art.at(47.5, 15.4)
    kinase.curve((-3.6, -0.8), [(-4.9, -3.5), (-1.4, -4.4), (0.5, -3.0), (3.0, -3.9), (4.1, -1.7), (2.8, -0.5), (1.5, 0), (0.4, -1.3), (-0.6, -0.6), (-2.6, 0.5), (-2.1, 1.0), (-3.6, -0.8)], "#E8B68F", COPPER, closed=True)
    kinase.curve((-3.6, 0.7), [(-1.4, 2.7), (0.35, -0.8), (1.7, 0.5), (3.3, 1.9), (2.1, 3.7), (0, 3.5), (-2.25, 4.3), (-4.5, 2.85), (-3.6, 0.7)], "#F2D5B7", COPPER, closed=True)
    kinase.oval(2.6, 0.0, 1.85, 0.9, GOLD, COPPER, 0.15, angle=-20)
    cas = art.at(85, 15.3)
    cas.curve((-1.1, -2.8), [(-3.6, -3.3), (-4.3, -0.6), (-2.6, 1.2), (-2.6, 3.5), (0.7, 4.6), (1.45, 2.25), (3.6, 2.05), (4.05, -0.65), (2.05, -1.75), (1.5, -3.4), (0, -3.9), (-1.1, -2.8)], "#BED7CC", TEAL, closed=True)
    for dy in (-0.52, 0.52):
        cas.curve((-4.6, 2.0 + dy), [(-1.9, 1.9 + dy), (1.8, -2.0 + dy), (4.6, -1.9 + dy)], edge=BLUE_INK, width=0.21)
    scissors(cas.at(1.75, -2.55, 0.51, 55))
    for x, title, subtitle in [(15.2, "IFN-γ / IFN-α", "JAK/STAT · ISRE"), (54.1, "MAPKi / TGF-β", "Kinase signaling"), (91.7, "APPM knockout", "CRISPR–Cas9")]:
        art.label(x, 13.55, title, 2.85, INK, True, "left")
        art.label(x, 17.6, subtitle, 2.46, MUTED, align="left")
    for x in (8.6, 47.5, 85):
        art.arrow((x, 20.3), (x, 22.9), "#7D959B")


def paired_readout(art):
    art.label(4.0, 89.2, "Paired readout", 2.86, BLUE_INK, True, "left")
    art.label(46.9, 89.2, r"9-mer position  $\Delta q_s$", 2.7, INK, True)
    art.label(94.4, 89.2, r"Locus share  $\Delta w_{\rm A,B,C,U}$", 2.7, INK, True)
    for y, name in [(94.0, "Baseline"), (98.9, "Perturbed")]:
        art.label(4.0, y, name, 2.52, INK, align="left")
    for i, x in enumerate(np.linspace(29.2, 64.9, 9)):
        anchor = i in (1, 8)
        for y, perturbed in [(94.0, False), (98.9, True)]:
            accent = 0.35
            if anchor and perturbed:
                accent = 0.77 if i == 1 else 0.17
            top = y - 1.45
            for fraction, color in [(1 - accent, "#CBDADE"), (accent, COPPER if anchor else "#648B9D")]:
                height = 2.9 * fraction
                art.ax.add_patch(mpatches.Rectangle((x - 1.65, top), 3.3, height, transform=art.transform, fc=color, ec="none", zorder=2))
                top += height
        art.label(x, 102.8, str(i + 1), 2.30, COPPER if anchor else MUTED, bold=anchor)
    share_colors = (*LOCUS_COLORS, "#C6D2D6")
    for y, widths in [(94.0, (17, 8, 7, 4)), (98.9, (11, 15, 6, 4))]:
        left = 76.4
        for width, color in zip(widths, share_colors):
            art.ax.add_patch(mpatches.Rectangle((left, y - 1.39), width, 2.78, transform=art.transform, fc=color, ec="white", lw=0.13 * art.pt, zorder=2))
            left += width
    for x, name, col in zip((76.8, 82.8, 88.8, 94.8), ("A", "B", "C", "Unass."), share_colors):
        art.oval(x, 102.8, 1.16, 1.16, col)
        art.label(x + 1.4, 102.8, name, 2.30, MUTED, align="left")


def make_graphical_abstract() -> None:
    fig = plt.figure(figsize=(5.5, 5.5), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 120), ylim=(120, 0))
    ax.axis("off")
    art = VectorArt(ax)
    art.label(3.85, 5.25, "Paired HLA-I shifts track signaling", 4.10, INK, True, "left")
    art.label(116.1, 5.5, "11 human datasets", 2.60, MUTED, align="right")
    perturbation_inputs(art)

    inset_width = 0.938
    inset_height = inset_width * 70 / 120
    section = fig.add_axes((0.031, 1 - 23.5 / 120 - inset_height, inset_width, inset_height))
    section.set(xlim=(0, 120), ylim=(70, 0))
    section.axis("off")
    cell = VectorArt(section)
    processing_section(cell, abstract=True)
    cell.label(53.5, 55.0, "HLA-I 9-mer", 2.65, BLUE_INK, True, "left")
    peptide(cell, [(54.4 + i * 2.0, 59.2 + 0.56 * np.sin(i * 0.7)) for i in range(9)], anchors=(1, 8), color="#7493A1", diameter=1.47)
    cell.label(56.3, 63.9, "P2", 2.35, COPPER)
    cell.label(70.5, 63.9, "P9", 2.35, COPPER)
    biopsy_admixture(cell.at(99.6, 59.2, 0.81))
    cell.label(104.1, 53.3, "Unpaired biopsy", 2.55, MUTED, True)
    cell.label(104.1, 65.3, "Stromal admixture", 2.45, MUTED)
    cell.line([(106.6, 58.0), (109.4, 60.8)], "#8E9DA3", 0.43)
    cell.line([(106.6, 60.8), (109.4, 58.0)], "#8E9DA3", 0.43)

    paired_readout(art)
    art.line([(3.9, 105.7), (116.1, 105.7)], "#CFDADF", 0.22)
    transfer = pd.read_csv(RES / "exp9_post_meeting/positional_ablation_and_subsets.csv")
    auc = transfer[transfer.sequence_coding == "Isobaric_IL_Harmonized"].set_index("subset_key").loso_strict_auroc
    pairs = pd.read_csv(RES / "remediation/decoder_pair_metrics.csv")
    pairs = pairs[(pairs.model=="Full P1-P9") & (pairs.tuning=="corrected") & (pairs.restriction=="union")].set_index("comparison")
    within_pairs, total_pairs = pairs.at["within study", "pairs"], pairs.at["pooled", "pairs"]
    for x, score, metric, detail, color in [
        (20.5, f"{auc['Only_P2']:.3f}", "P2 alone", "Pooled LOSO AUROC", BLUE_INK),
        (60.0, f"{auc['Conditional_HLA_ABC_Shares_2df']:.3f}", "HLA-A/B/C shares", "Pooled LOSO AUROC", COPPER),
        (99.5, f"{within_pairs} / {total_pairs}", "Within-study pairs", "IFN versus MAPKi", TEAL),
    ]:
        art.label(x, 109.75, score, 4.35, color, True)
        art.label(x, 114.10, metric, 2.65, INK, True)
        art.label(x, 117.37, detail, 2.35, MUTED)
    save_fig(fig, "graphical_abstract", svg=True, tight=False)


# Fixed chemistry-grouped ordering of the 19 I=L-harmonized amino acids (for Figure 3B & Figure S6)
CHEM_AA_ORDER = [
    ("L", "L/I", "Hydrophobic", C_BLUE),
    ("V", "V", "Hydrophobic", C_BLUE),
    ("M", "M", "Hydrophobic", C_BLUE),
    ("A", "A", "Hydrophobic", C_BLUE),
    ("F", "F", "Hydrophobic", C_BLUE),
    ("Y", "Y", "Hydrophobic", C_BLUE),
    ("W", "W", "Hydrophobic", C_BLUE),
    ("P", "P", "Proline", C_GOLD),
    ("G", "G", "Polar", C_GREEN),
    ("S", "S", "Polar", C_GREEN),
    ("T", "T", "Polar", C_GREEN),
    ("N", "N", "Polar", C_GREEN),
    ("Q", "Q", "Polar", C_GREEN),
    ("C", "C", "Polar", C_GREEN),
    ("R", "R", "Basic", C_VERM),
    ("K", "K", "Basic", C_VERM),
    ("H", "H", "Basic", C_VERM),
    ("E", "E", "Acidic", C_PURP),
    ("D", "D", "Acidic", C_PURP),
]
CHEM_DIVIDERS = [6.5, 7.5, 13.5, 16.5]


def same_allele_splits():
    rows = read_table("track_a", "task_a2_sibling_hla_control.tsv")
    return rows.query("allele_filter_regime == 'Strict_HLA_Binder_500nM'").set_index("contrast")


def make_fig1() -> None:
    fig = plt.figure(figsize=(6.80, 7.75))
    a = panel(fig, 0.18, 0.07, 6.65, 3.09)
    draw_fig1_section(a)
    add_panel_label(a, "A", 0.045, 0.03)
    bt = panel(fig, 1.65, 3.49, 3.12, 4.12)
    bb = panel(fig, 1.65, 4.62, 3.12, 5.25)
    c = panel(fig, 3.94, 3.53, 6.65, 5.24)
    add_panel_label(bt, "B", 0.045, 3.12)
    add_panel_label(c, "C", 3.42, 3.12)

    newey = read_table(E7, "exp7b_newey_representation_ladder.tsv").set_index("representation").loc["R1_Coarse96"]
    arms = read_table("remediation", "assay_arm_counts.csv")
    treated = arms.query("study == 'Newey2019' and modality == 'peptide' and condition in ['IFNg', 'TRAM']")
    patients = read_table(E1, "velz_microenvironment_patient_scores.tsv")
    ari = read_table(E8, "velz_ari_all_pairs.csv").query("metric == 'ARI' and k == 4").set_index(["first", "second"]).score
    newey_values = [newey.single_sample_loo_bal_acc, newey.single_within_org_concordance, newey.paired_shift_loo_concordance]
    velz_values = [ari["RNA", "methylation"], ari["coarse96", "methylation"], ari["RNA", "coarse96"]]
    year = int(treated.dates_or_years.unique().item())
    for ax, values, labels, colors, chance, bounds, ticks, unit in [
        (bt, newey_values, ["Global cross-donor cutoff", "Single-sample within PDO", "Paired shift within PDO"],
         [C_VERM, C_BLUE, C_SKY], 0.5, (0.10, 1.25), [0.5, 0.75, 1], "Balanced accuracy / concordance"),
        (bb, velz_values, ["Bulk RNA vs. DNA meth.", "P4–P7 bulge vs. DNA meth.", "P4–P7 bulge vs. Bulk RNA"],
         [C_GREEN, C_GOLD, C_VERM], 0, (-0.06, 0.94), [0, 0.4, 0.8], "Cluster agreement (ARI)"),
    ]:
        y = np.arange(len(values))[::-1]
        ax.axvline(chance, ls="--", color=C_GRAY, lw=0.75)
        ax.hlines(y, chance, values, colors=colors, lw=1.5)
        for yi, value, color, marker in zip(y, values, colors, ["o", "s", "D"]):
            ax.plot(value, yi, marker, color=color, ms=4.1)
            ax.annotate(f"{value:.2f}", (value, yi), xytext=(-5 if value < chance else 5, 0),
                        textcoords="offset points", ha="right" if value < chance else "left", va="center", fontsize=7, weight="bold")
        ax.set(yticks=y, yticklabels=labels, ylim=(-0.45, 2.58), xlim=bounds, xticks=ticks)
        ax.set_xlabel(unit, fontsize=7, labelpad=1)
        ax.text(chance, 1.01, "Chance", transform=ax.get_xaxis_transform(), ha="center", color=MUTED, fontsize=7)
    page_text(fig, 0.27, 3.25, f"Newey {year} PDOs, n={treated.included.sum()}", weight="bold")
    page_text(fig, 0.27, 4.49, f"Velz tumors, N={len(patients)}", weight="bold")

    col = read_table(E1, "velz_angiogenesis_collinearity.tsv").set_index("covariate")
    partial = json.loads((RES / E1 / "summary.json").read_text())["velz_microenvironment"]
    for subgroup, color, marker in zip(["WNT", "SHH", "G3", "G4"], [C_GOLD, C_VERM, C_BLUE, C_GREEN], ["o", "s", "^", "D"]):
        g = patients[patients.molecular_subgroup == subgroup]
        c.scatter(g.hla_i_b2m_mrna, g.angiogenesis_target, s=22, color=color, marker=marker,
                  edgecolors="white", linewidth=0.4, label=subgroup, zorder=3)
    ols_band(c, patients.hla_i_b2m_mrna, patients.angiogenesis_target)
    hla = col.loc["hla_i_b2m_mrna"]
    significance = "NS" if partial["p_pred_target_given_subgroup_and_microenv"] >= 0.05 else "P < 0.05"
    c.text(0.025, 0.975, f"HLA-I/B2M r = {hla.pearson_r_target:.2f}, P = {scientific_p(hla.pearson_p_target)}\n"
           f"Endo. r = {col.at['endothelial_mrna','pearson_r_target']:.2f} | Myel. r = {col.at['myeloid_mrna','pearson_r_target']:.2f}\n"
           f"Stroma-adj. peptide r = {partial['r_pred_target_given_subgroup_and_microenv']:.2f}, {significance}",
           transform=c.transAxes, va="top", fontsize=7, bbox=CARD)
    c.set(ylim=(0.62, 4.48), xlabel="Biopsy HLA-I/B2M mRNA (log₂)", ylabel="Bulk angiogenesis mRNA")
    above(c, 4, y=1.04)

    axes = [panel(fig, left, 5.98, right, 7.16) for left, right in [(0.86, 2.28), (2.56, 4.26), (4.56, 6.29)]]
    add_panel_label(axes[0], "D", 0.045, 5.71)
    order = COHORTS + ["MaMel 24h", "MaMel 72h", "A375 TGFb", "SKMEL5 MEKi"]
    data = same_allele_splits().loc[order]
    gene_null = read_table(E6, "disattenuation_and_sibling_null.tsv").set_index("background").rename(index={"A375": "A375 TGFb"})
    pair_null = read_table("track_a", "a2_replicate_noise.tsv").query(
        "scope == 'all' and reference == 'within_arm_HC2_wild'").set_index("contrast")
    # MaMel's vehicle-isotope comparisons have different pair denominators.
    np.testing.assert_allclose(pair_null.observed_pair, data.loc[pair_null.index, "frac_pairs_same_allele_gt2x"])
    y = np.r_[np.arange(6), 6.55, 7.55]
    for i, (ax, column, limit, label) in enumerate(zip(axes,
            ["r2_overall_all", "frac_genes_gt2x_all", "frac_pairs_same_allele_gt2x"], [24, 82, 68],
            ["Parent-protein R² (%)", "Multi-ligand genes\n>2× split (%)", "Same-gene, same-allele\npairs >2× (%)"])):
        values = 100 * data[column]
        if i < 2:
            ax.barh(y, values, height=0.52, color=[C_VERM, C_BLUE][i])
        if i:
            null = 100 * (gene_null.multiplicity_noise_null_gt2x if i == 1 else pair_null.null_mean_pair).reindex(order)
            if i == 2:
                ax.hlines(y, null, values, color="#9CAFB0", lw=1.1)
                ax.scatter(values, y, s=21, c=TEAL, zorder=3)
                ax.text(1.14, 1.05, "Null", transform=ax.transAxes, ha="center", fontsize=7, weight="bold")
                for yi, value in zip(y, null):
                    ax.text(1.14, yi, f"{value:.1f}%" if pd.notna(value) else "—",
                            transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7, color=MUTED)
            ax.scatter(null, y, marker="D", s=16, facecolors="none", edgecolors=INK, lw=0.9, zorder=4, clip_on=False)
        for k, (yi, val) in enumerate(zip(y, values)):
            start = max(val, null.iloc[k]) if i == 2 and pd.notna(null.iloc[k]) else val
            ax.annotate(f"{val:.1f}%", (start, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
        ax.axhline(5.78, ls="--", color=C_GRAY, lw=0.65)
        ax.set(ylim=(8.1, -0.55), xlim=(0, limit), yticks=y, xlabel=label)
        ax.tick_params(axis="y", length=0, labelleft=i == 0)
        if i == 0:
            ax.set_yticklabels([s.replace("TGFb", "TGF-β") for s in order])
    page_text(fig, 0.85, 5.78, "IFN-γ  /  non-IFN below dashed line", color=MUTED)
    axes[-1].legend(handles=[Line2D([], [], ls="none", marker="D", ms=4, mfc="none", mec=INK,
                                    label="Replicate noise null")], frameon=False, fontsize=7,
                    loc="lower right", bbox_to_anchor=(1, 1.025))
    save_fig(fig, "fig1_concentration_decoupling", svg=True)


def harmonized_tables():
    positions = read_table(E9, "positional_ablation_and_subsets.csv")
    transfer = read_table(E8, "cross_transfer_all_representations_db_vs_il.csv")
    coding = "Isobaric_IL_Harmonized"
    return (positions[positions.sequence_coding == coding].set_index("subset_key"),
            transfer[transfer.sequence_coding == coding].set_index("representation"))


def make_fig_distributional() -> None:
    fig = plt.figure(figsize=(6.80, 7.20))
    a = panel(fig, 1.76, 0.48, 4.91, 1.96)
    add_panel_label(a, "A", 0.045, 0.065)
    positions, transfer = harmonized_tables()
    metrics = read_table("remediation", "decoder_pair_metrics.csv")
    pairs = metrics.query("restriction == 'union'").set_index(["model", "tuning", "comparison"])
    raw = pairs.loc[("HLA-B mass", "unfitted", "pooled")]
    fit = read_table(E8, "kitagawa_oaxaca_locus_vs_motif_decomposition.csv")
    coverage = fit.query("regime == 'MHCflurry35_Hard_500nM' and sequence_coding == 'Refit_Assigned_Coverage_Only_1df'").iloc[0]
    # On the assigned-coverage refit these legacy fields are LOLO and strict LOSO.
    items = [("Raw HLA-B share (weight-free)", np.nan, raw.auroc, "HLA-B mass"),
             ("Total HLA-assigned fraction", coverage.auroc_projected_between_locus,
              coverage.auroc_projected_within_locus, None)]
    for name, key, table, pair_key in [
        ("HLA-A/B/C locus shares", "Conditional_HLA_ABC_Shares_2df", positions, "Conditional A/B/C"),
        ("P2 anchor composition", "Only_P2", positions, "P2"),
        ("Anchors (P2, P9)", "HLA_Anchors_P2_P9", positions, "P2+P9"),
        ("Source-gene share", "R5_SourceGene_Oracle", transfer, "Parent gene"),
        ("Exact 9-mer sequence", "R4_Peptide_Identity", transfer, "Exact identity IL"),
        ("Full 9-mer motif (P1–P9)", "Full_9mer_Motif_P1_to_P9", positions, "Full P1-P9"),
        ("Central P4–P7 4-class pairs", "Central_Bulge_4Class_Pairs", positions, None),
    ]:
        row = table.loc[key]
        items.append((name, row.lolo_auroc, row.loso_strict_auroc, pair_key))
    items.sort(key=lambda item: -item[2])
    a.axhspan(-0.5, 2.5, color="#F0F9FF", zorder=-2)
    a.axvline(0.5, color=C_GRAY, ls="--", lw=0.75)
    for y, (_, lo, so, key) in enumerate(items):
        if np.isfinite(lo):
            dy = 0.08 if abs(lo-so) < 0.03 else 0
            a.hlines(y, lo, so, color="#9CA9B1", lw=1.2)
            a.plot(lo, y-dy, "o", color=C_BLUE, ms=4.6)
            a.plot(so, y+dy, "s", color=C_GREEN, ms=4.2)
        else:
            a.plot(so, y, "D", mec=INK, mfc="white", ms=4.5)
        wins = "—"
        if key:
            pair = pairs.loc[(key, "corrected" if np.isfinite(lo) else "unfitted", "within study")]
            wins = f"{pair.wins + 0.5*pair.ties:g}"
        for xpos, value in [(1.15, f"{so:.3f}"), (1.43, wins)]:
            a.text(xpos, y, value, transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=7.4)
    nwithin = int(pairs.loc[("Full P1-P9", "corrected", "within study"), "pairs"])
    for xpos, name in [(1.15, "Strict LOSO"), (1.43, f"Within /{nwithin}")]:
        a.text(xpos, 1.036, name, transform=a.transAxes, ha="center", weight="bold", fontsize=7)
    a.set(yticks=range(len(items)), yticklabels=[r[0] for r in items], xlim=(0.10, 1.02),
          ylim=(len(items)-0.5, -0.5), xlabel="Held-out AUROC", xticks=[0.25, 0.50, 0.75, 1])
    nlin = transfer.n_unique_lineages.unique().item()
    studies = read_table(E8, "folds_loso_strict_5studies.csv")
    fig.legend(handles=[Line2D([], [], ls="none", marker=mk, color=color, mfc=face, ms=4.4, label=name)
                        for mk, color, face, name in [
                            ("o", C_BLUE, C_BLUE, f"Cross-lineage ({nlin} lines)"),
                            ("s", C_GREEN, C_GREEN, f"Cross-study ({studies.fold_id.nunique()} cohorts)"),
                            ("D", INK, "white", "Weight-free (cross-study)")]],
               loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=3, frameon=False, fontsize=7,
               handlelength=1, handletextpad=0.35)
    page_text(fig, 6.68, 2.18, f"{nwithin} of {int(raw.pairs)} pairs within study", ha="right", color=MUTED)

    left = panel(fig, 1.00, 3.13, 1.86, 4.33)
    right = panel(fig, 2.32, 3.13, 3.18, 4.33)
    add_panel_label(left, "B", 0.045, 2.49)
    gaps = read_table("remediation", "decomposition_sensitivities.csv").query("omitted_study == 'none'")
    gaps = gaps.set_index(["tuning", "strata", "weighting"])
    for ax, tuning, heading in [(left, "corrected", "Nested CV"),
                                (right, "historical", "Historical")]:
        ax.text(0.40, 1.06, heading, transform=ax.transAxes, ha="center", weight="bold", fontsize=7)
        ax.text(1.21, 1.06, "% within", transform=ax.transAxes, ha="center", fontsize=7)
        labels = []
        for y, (group, weight, label) in enumerate([
                ("locus", "contrast", "Locus pooled"), ("locus", "study within class", "Locus study-eq."),
                ("allele", "contrast", "Allele pooled"), ("allele", "study within class", "Allele study-eq.")]):
            row = gaps.loc[(tuning, group, weight)]
            labels.append(label)
            ax.barh(y, row.within_group, height=0.55, color=C_BLUE)
            base = row.within_group if row.within_group * row.between_group > 0 else 0
            ax.barh(y, row.between_group, left=base, height=0.55, color=C_GOLD)
            ax.plot(row.total, y, "D", color=INK, ms=4)
            ax.text(1.21, y, f"{row.within_pct:.0f}%", ha="center", va="center", transform=ax.get_yaxis_transform(), fontsize=7)
        ax.axvline(0, color=C_GRAY, lw=0.7)
        ax.set(xlim=(-3.4, 2.2), ylim=(3.55, -0.55), yticks=range(4), xticks=[-3, 0, 2])
        ax.set_yticklabels(labels if ax is left else [])
        ax.tick_params(axis="y", length=0)
    page_text(fig, 2.01, 4.67, "IFN-γ minus MAPKi score gap", ha="center", fontsize=8)
    legend = [mpatches.Patch(color=C_BLUE, label="Within (Δμ)"),
              mpatches.Patch(color=C_GOLD, label="Between (Δw)"),
              Line2D([], [], marker="D", ls="none", color=INK, ms=4, label="Net")]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.28, 1-2.66/7.20), ncol=3,
               frameon=False, fontsize=7, columnspacing=0.8, handlelength=1.1)

    c = panel(fig, 0.47, 5.34, 3.53, 6.62)
    d = panel(fig, 4.17, 5.34, 6.66, 6.62)
    add_panel_label(c, "C", 0.045, 4.89)
    add_panel_label(d, "D", 3.65, 4.89)
    ext = read_table(E8, "external_frozen_decoder_bridge_results.csv")
    stems = [f"HAP1_{tag}_IFNg_vs_UNT_" for tag in ["WT", "ERAP1_KO", "TAP1_KO", "TAP2_KO"]]
    pool = ext.set_index("contrast").loc[[s+"Pooled" for s in stems] + ["ECN90_BetaCell_IFNa_vs_Basal_RepFreq351"]]
    x = np.arange(len(pool))
    within, between = pool.frozen_within_locus_IL, pool.frozen_between_locus_IL
    c.bar(x, within, width=0.54, color=C_BLUE, label="Within-locus motif")
    c.bar(x, between, bottom=np.where(within*between > 0, within, 0), width=0.54, color=C_GOLD, label="Between-locus share")
    c.scatter(x, pool.frozen_linear_shift_IL, marker="D", s=38, c=C_GREEN, edgecolors="white", lw=0.6, label="Net shift", zorder=4)
    reps = ext[ext.dataset == "Aranha2026_PXD085470_ReplicatePairs"]
    for xi, stem in enumerate(stems):
        values = reps[reps.contrast.str.startswith(stem+"Rep")].frozen_linear_shift_IL
        c.scatter(xi + np.linspace(-0.19, 0.19, len(values)), values, s=11, c=INK, edgecolors="white", lw=0.4, zorder=5)
    gate = -pool.frozen_intercept_IL.unique().item()
    c.axhline(gate, ls="--", lw=1.1, color=C_VERM)
    c.annotate(f"IFN call cutoff ({gate:+.2f})", (0.05, gate), xytext=(-0.4, 7.8),
               color=COPPER, fontsize=7, arrowprops=dict(arrowstyle="-", color=COPPER, lw=0.6))
    c.text(0.02, 0.97, f"Within-locus > 0 in {reps.frozen_within_locus_IL.gt(0).sum()}/{len(reps)} HAP1 reps",
           transform=c.transAxes, va="top", fontsize=7, bbox=CARD)
    c.axvline(3.51, color=C_GRAY, ls=":", lw=0.75)
    names = ["HAP1 WT", "ERAP1-KO", "TAP1-KO", "TAP2-KO", "ECN90\n+IFN-α"]
    c.set(xticks=x, xticklabels=[f"{name}\n(B₀={v:.0%})" for name, v in zip(names, pool.w0_HLA_B)],
          xlim=(-0.5, 4.5), ylim=(-3.4, 26.8), ylabel="Frozen decoder shift")
    above(c, 3, y=1.04)

    did = read_table(E8, "skmel28_mock_adjusted_did.csv").query("readout == 'PosAA180 (I=L Harmonized)'").set_index("time_h")
    dates = read_table("remediation", "skmel_reference_pulse.csv").groupby("cell").date.first()
    for j, (hours, row) in enumerate(did.sort_index().iterrows()):
        x0 = 2.65*j
        for key, label, color, mark in [("wt", "Sensitive wt", C_GREEN, "o"), ("dr", "Resistant dr", C_VERM, "s")]:
            date = pd.Timestamp(dates[f"SKMel28_{key}"]).strftime("%b %-d")
            d.plot([x0, x0+1], [row[key+"_mock"], row[key+"_treated"]], marker=mark, ms=4.8, lw=1.4,
                   color=color, label=f"{label} ({date})" if j == 0 else None)
        bx = x0+1.22
        adj = row.dr_treated + row.mock_gap_wt_minus_dr
        d.plot([bx, bx], [row.dr_treated, adj], ls=":", color=MUTED, lw=0.75)
        d.plot([bx-0.09, bx, bx, bx-0.09], [adj]*2+[row.wt_treated]*2, color=INK, lw=0.8)
        d.text(x0+0.56, 1.47, f"Mock-adj. Δ = {row.mock_adjusted_did:+.2f}", ha="center", fontsize=7)
        d.text(x0+0.5, -1.08, f"{hours} h", ha="center", fontsize=7, color=MUTED)
    d.axhline(0, ls=":", lw=0.7, color=C_GRAY)
    d.axvline(1.88, ymin=0.13, ls=":", lw=0.7, color=C_GRAY)
    d.set(xticks=[0, 1, 2.65, 3.65], xticklabels=["Mock", "MAPKi"]*2,
          xlim=(-0.65, 4.37), ylim=(-1.62, 1.78), ylabel="SK-Mel-28 9-mer score (I=L)")
    audit = json.loads((RES / E8 / "uke_mel_105b_genotype_and_overlap_audit.json").read_text())
    shared = audit["shared_4digit_alleles_with_SKMel28_under_either_list"]
    auc = audit["skmel28_auroc_8runs_PosAA180_IL"]
    d.text(0.5, 0.023, f"{shared} shared 4-digit alleles · AUROC = {auc:.2f}", transform=d.transAxes,
           ha="center", fontsize=7, color=MUTED)
    above(d, 1, y=1.04)

    e = panel(fig, 4.28, 3.08, 6.68, 4.33)
    add_panel_label(e, "E", 3.65, 2.49)
    restrictions = ["union", "shared in both arms", "unseen sequences", "unseen all mapped genes and IL sequences"]
    pooled = metrics.query("comparison == 'pooled'").pivot(index="restriction", columns=["model", "tuning"], values="auroc")
    e.axhline(0.50, ls="--", lw=0.7, color=C_GRAY, zorder=0)
    for model, tuning, name, color, marker, dy in [
        ("Conditional A/B/C", "corrected", "Conditional A/B/C", C_BLUE, "o", -4),
        ("P2", "corrected", "P2", C_GREEN, "s", -1),
        ("HLA-B mass", "unfitted", "Raw HLA-B", C_GOLD, "D", 7),
        ("Full P1-P9", "corrected", "Full P1–P9", C_VERM, "^", 0),
    ]:
        values = pooled.loc[restrictions, (model, tuning)]
        e.plot(range(4), values, marker=marker, color=color, ms=5.1 if tuning == "unfitted" else 4.4,
               lw=1.1, mfc="none" if tuning == "unfitted" else color, label=name)
        e.annotate(f"{values.iloc[-1]:.2f}", (3, values.iloc[-1]), xytext=(5, dy),
                   textcoords="offset points", va="center", fontsize=7, color=INK)
    e.set(xticks=range(4), xticklabels=["All 9-mers", "Shared\nboth arms", "Unseen\nsequences", "Unseen genes\n+ sequences"],
          xlim=(-0.18, 3.57), ylim=(0.27, 1.04), yticks=[0.3, 0.5, 0.7, 0.9], ylabel="Strict LOSO AUROC")
    above(e, 2, y=1.06)
    save_fig(fig, "fig_distributional_sensing_scope")


def draw_pssm_heatmap(ax, cbax, logo, field, label, *, decoder=False):
    matrix = logo.pivot(index="aa", columns="position", values=field).loc[[a[0] for a in CHEM_AA_ORDER], range(1, 10)]
    limit = matrix.abs().max().max()
    im = ax.imshow(matrix, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit, interpolation="nearest")
    for y in CHEM_DIVIDERS:
        ax.axhline(y, lw=0.45, color="#475569", alpha=0.7)
    if decoder:
        threshold = matrix.abs().stack().quantile(0.97)
        for row, col in np.argwhere(matrix.abs().to_numpy() >= threshold):
            ink = "white" if abs(matrix.iat[row, col]) > limit * 0.55 else INK
            ax.add_patch(mpatches.Rectangle((col-0.46, row-0.44), 0.92, 0.88, fill=False, ec=ink, lw=1.0))
    else:
        for i, (_, _, _, color) in enumerate(CHEM_AA_ORDER):
            ax.add_patch(mpatches.Rectangle((-0.69, i-0.5), 0.16, 1, fc=color, ec="none", clip_on=False))
        groups = pd.Series([row[2] for row in CHEM_AA_ORDER])
        for name, indices in groups.groupby(groups, sort=False).groups.items():
            lo, hi = min(indices)-0.40, max(indices)+0.40
            ax.plot([-1.45, -1.64, -1.64, -1.45], [lo, lo, hi, hi], color=MUTED, lw=0.65, clip_on=False)
            ax.text(-1.8, (lo+hi)/2, "Pro" if name == "Proline" else name, ha="right", va="center",
                    fontsize=7, color=MUTED)
    ax.set(xticks=range(9), xticklabels=[f"P{i}" for i in range(1,10)], xlim=(-0.5, 8.5),
           yticks=range(len(matrix)), yticklabels=[] if decoder else [a[1] for a in CHEM_AA_ORDER])
    ax.tick_params(labelsize=7, length=0)
    ax.tick_params(axis="y", pad=5)
    for i in (1, 8):
        ax.get_xticklabels()[i].set(color=COPPER, weight="bold")
    for x, name in [(0, "N-trim"), (1, "Anchor"), (4.5, "TCR bulge"), (8, "Anchor")]:
        ax.text(x, -0.10 if x != 1 else -0.16, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=MUTED)
    cb = ax.figure.colorbar(im, cax=cbax)
    cb.set_label(label, fontsize=7.4, labelpad=2)
    cb.ax.tick_params(labelsize=7, pad=2, length=2)
    cb.outline.set_linewidth(0.45)


def make_fig_anatomy_and_logos() -> None:
    fig = plt.figure(figsize=(6.80, 7.35))
    grid = panel(fig, 1.51, 0.43, 3.80, 2.12)
    auc = panel(fig, 3.98, 0.43, 5.25, 2.12)
    case = panel(fig, 5.92, 0.43, 6.67, 2.12)
    add_panel_label(grid, "A", 0.045, 0.05)
    ab, transfer = harmonized_tables()
    identity = read_table("remediation", "skmel_identity.csv").set_index("feature").auroc
    rows = [
        ("HLA-A/B/C shares", "Conditional_HLA_ABC_Shares_2df", [], "A/B/C"),
        ("P2 anchor only", "Only_P2", [2], ""),
        ("Anchors (P2, P9)", "HLA_Anchors_P2_P9", [2, 9], ""),
        ("Per-locus 9-mer (A/B/C)", "Locus_Stratified_ABC_Mass_3x180", range(1,10), "3×loc"),
        ("Full 9-mer (P1–P9)", "Full_9mer_Motif_P1_to_P9", range(1,10), ""),
        ("Non-anchors (P1, P3–P8)", "All_NonAnchor_P1_P3_to_P8", [1, 3, 4, 5, 6, 7, 8], ""),
        ("Flanks (P1, P3, P8)", "Trimming_Secondary_P1_P3_P8", [1, 3, 8], ""),
        ("TCR bulge (P4–P7)", "Central_Bulge_Residues_P4_to_P7", range(4,8), ""),
        ("TCR bulge (4-class)", "Central_Bulge_4Class_Pairs", range(4,8), "4-cls"),
        ("Position-pooled avg.", "Position_Pooled_AA20", range(1,10), "Avg"),
        ("Exact 9-mer match", "R4_Peptide_Identity", [], "Seq"),
        ("Source-gene share", "R5_SourceGene_Oracle", [], "Gene"),
    ]
    for y, (name, key, columns, badge) in enumerate(rows):
        for i in range(1, 10):
            grid.add_patch(mpatches.Rectangle((i-0.41, y-0.32), 0.82, 0.64,
                           fc="#334155" if i in columns else "#F1F5F9",
                           ec=COPPER if i in (2, 9) else "#CBD5E1", lw=0.5))
        if badge:
            grid.text(10.7, y, badge, ha="center", va="center", fontsize=7,
                      bbox=dict(boxstyle="round,pad=0.11", fc="#EFF2F4", ec="#CBD5E1", lw=0.5))
        if key in ab.index:
            lo, so, sk = ab.loc[key, ["lolo_auroc", "loso_strict_auroc", "skmel28_8run_auroc"]]
        else:
            lo, so = transfer.loc[key, ["lolo_auroc", "loso_strict_auroc"]]
            sk = identity.at["peptides" if badge == "Seq" else "genes"]
        auc.plot(lo, y-0.12, "o", ms=3.9, color=C_BLUE, label="Cross-lineage" if y == 0 else None)
        auc.plot(so, y+0.12, "s", ms=3.7, color=C_GREEN, label="Cross-study" if y == 0 else None)
        auc.text(1.22, y, f"{so:.3f}", transform=auc.get_yaxis_transform(), fontsize=7, ha="center", va="center")
        case.plot(sk, y, "^", color=C_VERM, ms=4.3, label="SK-Mel-28" if y == 0 else None)
    for ax in (grid, auc, case):
        ax.set_ylim(len(rows)-0.5, -0.5)
        for boundary in [2.5, 8.5]:
            ax.axhline(boundary, color="#AAB7BE", lw=0.65, zorder=0)
    grid.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xticks=[*range(1,10), 10.7],
             xticklabels=[f"P{i}" for i in range(1, 10)]+["Type"], xlim=(0.45, 11.73))
    grid.xaxis.tick_top()
    grid.tick_params(length=0)
    grid.spines[:].set_visible(False)
    for ax in (auc, case):
        ax.axvline(0.5, color=C_GRAY, lw=0.7, ls="--", zorder=0)
        ax.set(yticks=[], xlabel="AUROC", xticks=[0.5, 1])
    auc.set_xlim(0.15, 1.05)
    case.set_xlim(0.05, 1.08)
    above(auc, 2, y=1.103)
    above(case, 1, y=1.035)
    auc.text(1.22, 1.033, "LOSO", ha="center", transform=auc.transAxes, fontsize=7, weight="bold")

    first = panel(fig, 1.06, 2.63, 3.02, 4.65)
    second = panel(fig, 3.92, 2.63, 6.00, 4.65)
    bar1 = panel(fig, 3.10, 2.67, 3.20, 4.60)
    bar2 = panel(fig, 6.08, 2.67, 6.18, 4.60)
    add_panel_label(first, "B", 0.045, 2.56)
    logo = read_table("tables", "pssm_shift_and_decoder_logo_matrices.csv").query("sequence_coding == 'Isobaric_IL_Harmonized'")
    draw_pssm_heatmap(first, bar1, logo, "mean_dq_ifng_pp", "Mean IFN-γ shift Δq (pp)")
    draw_pssm_heatmap(second, bar2, logo, "frozen_beta_std", "Frozen decoder weight (β̂·SD)", decoder=True)
    page_text(fig, 6.67, 5.11, "Boxed: top 3% |weight|", color=MUTED, ha="right")

    c = panel(fig, 0.45, 5.83, 2.12, 6.96)
    d = panel(fig, 3.18, 5.57, 4.46, 6.96)
    e = panel(fig, 5.19, 5.57, 6.66, 6.96)
    for ax, label, left in [(c, "C", 0.045), (d, "D", 2.20), (e, "E", 4.60)]:
        add_panel_label(ax, label, left, 5.22)
    x = np.arange(1, 10)
    drop = ab.loc[[f"Drop_P{i}" for i in x]]
    only = ab.loc[[f"Only_P{i}" for i in x]]
    for pos, color in [(1, "#E5F2FA"), (2, "#FFF3DA"), (9, "#FFF3DA")]:
        c.axvspan(pos-0.38, pos+0.38, color=color, lw=0, zorder=-2)
    c.axhline(0.5, color=C_GRAY, ls=":", lw=0.6)
    c.plot(x, only.loso_strict_auroc, "--o", color=C_BLUE, lw=1.1, ms=3.4, label="Only (LOSO)")
    c.plot(x, drop.loso_strict_auroc, "-s", color=C_GREEN, lw=1.1, ms=3.4, label="Drop (LOSO)")
    c.plot(x, drop.skmel28_8run_auroc, "-^", color=C_VERM, lw=1.1, ms=3.7, label="Drop (SK-Mel-28)")
    c.set(xlim=(0.6, 9.55), ylim=(-0.15, 1.16), xticks=x,
          ylabel="Held-out AUROC", xlabel="Peptide residue position")
    for i, series, tx, ty, color in [
        (2, only.loso_strict_auroc, 2.85, 1.05, BLUE_INK),
        (2, drop.loso_strict_auroc, 4.22, 0.24, TEAL),
        (9, drop.loso_strict_auroc, 8.06, 0.87, TEAL),
        (1, drop.skmel28_8run_auroc, 2.65, -0.05, COPPER),
    ]:
        value = series.iloc[i-1]
        c.annotate(f"{value:.2f}", (i, value), xytext=(tx, ty), ha="center", va="center",
                   color=color, fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5),
                   arrowprops=dict(arrowstyle="-", shrinkB=3, lw=0.5, color=color))
    above(c, 1, y=1.02)
    jsd = read_table(E9, "baseline_supertype_convergence_jsd.csv").set_index("comparison_level")
    strata = ["1_Single_4Digit_Allele_Pairs", "2b_PerLocus_HLA_B_Disjoint_Pairs", "2a_PerLocus_HLA_A_Disjoint_Pairs",
              "2c_PerLocus_HLA_C_Disjoint_Pairs", "4_Full_Donor_Repertoire_ZeroShared4DigitHLA",
              "3_Full_Donor_Repertoire_All16Lineages"]
    jsd = jsd.loc[strata]
    means = jsd.mean_jsd_Anchors_P2P9_bits
    donors = transfer.n_unique_lineages.unique().item()
    labels = [f"Alleles ({jsd.n_pairs.iloc[0]})", "Disjoint B", "Disjoint A", "Disjoint C",
              f"0 shared ({jsd.n_pairs.iloc[4]})", f"{donors} donors ({jsd.n_pairs.iloc[5]})"]
    for y, (mean, low, high, color, mk) in enumerate(zip(means, jsd.iqr25_Anchors_bits, jsd.iqr75_Anchors_bits,
                                                         [C_GOLD]+["#475569"]*3+[TEAL]*2, ["D"]+["o"]*3+["s"]*2)):
        d.hlines(y, low, high, color=color, lw=2)
        d.plot(mean, y, marker=mk, ms=4.5, color=color)
        d.text(1.0, y, f"{mean:.2f}", transform=d.get_yaxis_transform(), ha="right", va="center", fontsize=7)
    d.set(yticks=range(6), yticklabels=labels, ylim=(8.75, -0.7), xlim=(0.16, 1.36),
          xticks=[0.2, 0.5, 0.8], xlabel="P2+P9 JSD (bits)")
    d.plot([0.80, 0.83, 0.83, 0.80], [0, 0, 4, 4], color=MUTED, lw=0.7)
    d.text(0.86, 2, f"{means.iloc[4]/means.iloc[0]-1:.1%}".replace("-", "−"), rotation=90, fontsize=7, va="center")
    overlap = read_table(E9, "disjoint_genotype_overlap.csv")
    count = len(overlap)
    ab_shared, kir = overlap.n_shared_AB.gt(0).sum(), overlap.n_shared_AB_or_KIR.gt(0).sum()
    d.text(0.98, 0.025, f"A/B supertype: {ab_shared}/{count} ({ab_shared/count:.1%})\n"
           f"Incl. HLA-C KIR: {kir}/{count} ({kir/count:.1%})", transform=d.transAxes,
           ha="right", fontsize=7, va="bottom", bbox=CARD)

    anchors = [(2, aa) for aa in ("P", "E", "A", "L/I", "Y")] + [(9, aa) for aa in ("L/I", "M", "R", "K")]
    signature = logo.set_index(["position", "aa_display"]).loc[anchors]
    y = np.arange(len(signature))
    e.axvline(0, color=C_GRAY, lw=0.7)
    e.axhline(4.5, color="#AAB6BF", lw=0.6)
    for treatment, name, dy, color, marker in [("ifng", "IFN-γ", -0.17, C_BLUE, "o"), ("mapki", "MAPKi", 0.17, C_GOLD, "s")]:
        e.errorbar(signature[f"mean_dq_{treatment}_pp"], y+dy, xerr=signature[f"sem_dq_{treatment}_pp"],
                   fmt=marker, color=color, ms=3.3, lw=0.9, capsize=1.6, label=name)
    e.set(yticks=y, yticklabels=[f"P{p}  {aa}" for p, aa in anchors], ylim=(8.65, -0.65),
          xticks=[-4, 0, 4, 8], xlabel="Mean anchor shift (pp)")
    above(e, 2, y=1.03)
    save_fig(fig, "fig_representation_anatomy_and_logos", svg=True)


def patient_scatter(ax, patients, xcol, ycol, color, offsets):
    x, y = patients[xcol], patients[ycol]
    ols_band(ax, x, y)
    ax.scatter(x, y, s=30, color=color, edgecolors="white", linewidths=0.5, zorder=3)
    for patient, xi, yi in zip(patients.sample_id, x, y):
        short = patient.split("-")[-1]
        ax.annotate(short, (xi, yi), xytext=offsets[short], textcoords="offset points",
                    fontsize=7, color="#334155", va="center", ha="center",
                    bbox=dict(fc="white", ec="none", pad=0.65, alpha=0.86),
                    arrowprops=dict(arrowstyle="-", color="#A8B3BA", lw=0.55, shrinkA=1, shrinkB=3))


def make_fig2() -> None:
    """Figure 4. Lysine-adjusted yield, within-gene slopes and patient readouts."""
    fig = plt.figure(figsize=(6.80, 6.50))
    a = panel(fig, 1.68, 0.56, 3.22, 2.53)
    b = panel(fig, 3.92, 0.56, 6.65, 2.53)
    c = panel(fig, 0.61, 3.95, 1.94, 5.91)
    d = panel(fig, 2.93, 3.95, 4.41, 5.91)
    e = panel(fig, 5.18, 3.95, 6.66, 5.91)
    for ax, lab, x, y in [(a, "A", 0.045, 0.06), (b, "B", 3.45, 0.06),
                          (c, "C", 0.045, 3.16), (d, "D", 2.44, 3.16), (e, "E", 4.62, 3.16)]:
        add_panel_label(ax, lab, x, y)

    reg = read_table(E6, "monte_lysine_controlled_regression.tsv")
    predictors = ["log2_ub_sites", "log2_phos_sites", "log2_acetyl_sites", "secretory_er_membrane", "log2_spec_abundance"]
    labels = ["K-ε-GG ubiquitylation", "Phosphorylation", "Lysine acetylation", "Secretory / ER /\nmembrane", "MS spectral abundance"]
    y = np.array([0, 1, 2, 3.35, 4.35])
    coeffs = reg.pivot(index="predictor", columns="outcome", values="std_beta").loc[predictors]
    for yi, (_, row) in zip(y, coeffs.iterrows()):
        a.plot([row.log2_hlai_peptides]*2+[row.log2_hlaii_peptides]*2, [yi-0.16, yi, yi, yi+0.16], color="#C4CDD2", lw=0.8)
    for offset, outcome, col, lab in [(-0.16, "log2_hlai_peptides", C_BLUE, "HLA-I yield"),
                                      (0.16, "log2_hlaii_peptides", C_PURP, "HLA-II yield")]:
        sub = reg[reg.outcome == outcome].set_index("predictor").loc[predictors]
        a.errorbar(sub.std_beta, y+offset, xerr=1.96*sub.hc3_se, fmt="o" if offset < 0 else "D", color=col, ms=4.5,
                   lw=1, capsize=2.5, label=lab)
    a.axvline(0, ls=":", lw=0.8, color=C_GRAY)
    a.axhline(2.66, ls="--", lw=0.6, color="#AAB6BF")
    n = json.loads((RES / E2 / "summary.json").read_text())["n_genes_across_gene_model"]
    a.set(yticks=y, yticklabels=labels, ylim=(4.93, -0.61), xlim=(-0.075, 0.41),
          xlabel=f"Std. partial β (lysine- &\nMW-adj., N={n:,})")
    above(a, 2, y=1.075, fontsize=7.2)

    flux = read_table(E2, "within_gene_across_patient_flux.tsv").set_index(["hla_class", "workflow"])
    flux = flux.loc[[(cls, wf) for cls in ["HLA-I", "HLA-II"] for wf in ["FT", "noIP"]]]
    x = np.arange(len(flux))
    for off, key, marker, color, label in [(-0.15, "prot", "s", C_GOLD, "Proteome β"),
                                          (0.15, "ub", "o", C_BLUE, "Ubiquitylome β")]:
        b.errorbar(x+off, flux["beta_"+key], yerr=1.96*flux[f"se_{key}_gene_clustered"],
                   fmt=marker, color=color, ms=4.5, lw=1, capsize=2.4, label=label)
    b.axhline(0, ls=":", color=C_GRAY, lw=0.75)
    b.axvline(1.5, ls="--", color="#AAB6BF", lw=0.65)
    noip = flux.loc[("HLA-I", "noIP")]
    b.text(0.035, 0.96, f"Shared single peptides ({int(noip.identical_peptide_n_obs):,} obs.)\n"
           f"Protein + Ub R² = {noip.identical_peptide_r2:.2%}", transform=b.transAxes, va="top",
           fontsize=7.1, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFAE9", ec=C_GOLD, lw=0.7))
    for xi, wf in enumerate(["FT", "noIP"]):
        row = flux.loc[("HLA-I", wf)]
        b.text(xi+0.15, row.beta_ub+1.96*row.se_ub_gene_clustered+0.025, f"P = {row.p_ub_gene_clustered:.3f}",
               ha="center", fontsize=7, color=BLUE_INK)
    workflows = {"FT": "Flow-through", "noIP": "Non-depleted"}
    b.set(xticks=x, xticklabels=[f"{cls}\n{workflows[wf]}" for cls, wf in flux.index],
          ylim=(-0.08, 0.24), xlim=(-0.5, 3.5), ylabel="Within-gene slope (95% CI)")
    above(b, 2, y=1.075, fontsize=7.2)

    pt = read_table(E2, "monte_patient_appm_and_ligandome.tsv")
    depth = read_table("remediation", "monte_depth.csv").set_index("adjustment")
    c.set(xlim=(-5.6, 9.4), ylim=(12.12, 13.20), xticks=[-4, 0, 4, 8], yticks=[12.2, 12.5, 12.8, 13.1],
          xlabel="APPM protein core\n(log₂ TMT, noIP)", ylabel="Detected HLA-I peptides (log₂)")
    counts = [5000, 6000, 7500, 9000]
    secondary = c.secondary_yaxis("right")
    secondary.set_yticks(np.log2(counts), labels=[f"{v:,}" for v in counts])
    secondary.tick_params(labelsize=7, pad=2, length=2)
    patient_scatter(c, pt, "appm_core_prot_noIP", "log2_n_hlai_peptides", C_GREEN, {
        "02145": (21, -8), "00199": (7, -11), "00169": (-8, -10), "00547": (-13, 13),
        "00579": (-2, -13), "01016": (8, 14), "01632": (15, 1), "01024": (11, 9),
        "01416": (-9, 6), "02549": (-12, 3)})
    c.text(0.35, 1.075, f"Unadjusted r = {depth.at['none','r']:.2f} (P = {depth.at['none','p']:.3f})\n"
           f"Total-signal adj. r = {depth.at['total_signal','r']:.2f} (P = {depth.at['total_signal','p']:.2f})",
           transform=c.transAxes, ha="center", va="bottom", fontsize=7, bbox=CARD)
    tests = read_table(E2, "monte_appm_readout_tests.tsv").set_index(["hypothesis", "workflow"])
    er = tests.loc[("ERAP1 protein vs mean peptide length", "noIP")]
    permutation = json.loads((RES / E8 / "summary.json").read_text())["monte_erap1_exact_10factorial_permutation"]
    d.set(xlim=(-4.25, 5.35), ylim=(8.80, 9.72), xticks=[-4, 0, 4], yticks=[8.8, 9.1, 9.4, 9.7],
          xlabel="Tumor ERAP1 protein\n(log₂ TMT, noIP)", ylabel="Mean HLA-I length (aa)")
    patient_scatter(d, pt, "erap1_prot_noIP", "mean_peptide_length", C_BLUE, {
        "02145": (9, 13), "00199": (-8, 16), "00169": (-10, 10), "00547": (18, 6),
        "00579": (7, -12), "01016": (-1, -13), "01632": (-13, -9), "01024": (5, 11),
        "01416": (13, 7), "02549": (13, 10)})
    d.text(0.5, 1.075, f"r = {er.pearson_r:.2f}\nP = {er.pearson_p:.3f}",
           transform=d.transAxes, va="bottom", ha="center", fontsize=7, bbox=CARD)

    pairs = read_table(E6, "monte_within_exact_allele_erap1.tsv")
    x, y = pairs.erap1_within_allele, pairs.len_within_allele
    e.axhline(0, ls="--", lw=0.65, color=C_GRAY)
    e.axvline(0, ls="--", lw=0.65, color=C_GRAY)
    ols_band(e, x, y)
    e.scatter(x, y, s=20, color=C_BLUE, edgecolors="white", lw=0.45, zorder=3)
    e.set(xlabel="Within-allele ERAP1\n(Δ log₂ TMT)", ylabel="Within-allele length (Δ aa)")
    e.text(0.5, 1.065, f"r = {permutation['observed_within_allele_r']:.2f}\n"
           f"perm. P = {permutation['exact_two_sided_patient_permutation_p']:.4f}\n"
           f"({pairs.allele.nunique()} alleles, N = {len(pairs)})", transform=e.transAxes,
           ha="center", va="bottom", fontsize=7, bbox=CARD)
    save_fig(fig, "fig2_monte_degradative_flux")


def make_fig3() -> None:
    """Figure 5. Detection floors, heavy-chain abundance and motif-specific shifts."""
    fig = plt.figure(figsize=(6.80, 6.95))
    a = panel(fig, 0.94, 0.85, 2.75, 2.68)
    b = panel(fig, 3.50, 0.96, 6.73, 2.52)
    c = panel(fig, 0.53, 4.00, 1.99, 5.35)
    sibling = panel(fig, 0.53, 5.66, 1.99, 6.48)
    d = panel(fig, 2.75, 4.00, 4.66, 6.27)
    e = panel(fig, 5.37, 4.00, 6.67, 6.27)
    for ax, lab, x, y in [(a, "A", 0.045, 0.05), (b, "B", 2.95, 0.05),
                          (c, "C", 0.045, 3.27), (d, "D", 2.12, 3.27), (e, "E", 4.77, 3.27)]:
        add_panel_label(ax, lab, x, y)

    e2f = read_table(E3, "censoring_bounds_all_programs.tsv").query("program == 'E2F_TARGETS'").set_index("background").loc[COHORTS]
    methods = [("theta_survivor", "Survivors", C_BLUE, "o"), ("theta_lod_min_bound", "Pooled minimum", C_VERM, "v"),
               ("theta_per_run_min", "Per-run minima", C_GREEN, "s"), ("theta_lod_p01_bound", "Pooled 1st pct", C_GOLD, "D")]
    if "theta_lod_p05_bound" in e2f:
        methods.append(("theta_lod_p05_bound", "Pooled 5th pct", C_PURP, "^"))
    y = np.arange(len(e2f))[::-1]
    # Separate coincident detection-floor estimates vertically within each cohort.
    offsets = np.linspace(0.29, -0.29, len(methods))
    a.hlines(y, e2f[[m[0] for m in methods]].min(axis=1), e2f[[m[0] for m in methods]].max(axis=1),
             color="#BFCAD0", lw=1, zorder=0)
    for dy, (key, name, color, marker) in zip(offsets, methods):
        a.scatter(e2f[key], y+dy, s=17, c=color, marker=marker, label=name, zorder=3)
    a.axvline(0, color=C_GRAY, lw=0.65, zorder=0)
    row = e2f.loc["UWB1.289"]
    for value, yy, offset, name, align in [
            (row.theta_lod_min_bound, offsets[1], (-5, -22), "min. floor", "right"),
            (row.theta_survivor, offsets[0], (-5, 9), "survivors", "center")]:
        separator = "\n" if name == "min. floor" else " "
        a.annotate(f"{value:+.2f}{separator}({name})".replace("-", "−"), (value, yy), xytext=offset,
                   textcoords="offset points", fontsize=7, weight="bold", ha=align, va="center",
                   bbox=dict(fc="white", ec="none", pad=0.7),
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkB=3))
    a.text(0.014, 0.973, "← Expected repression", transform=a.transAxes, fontsize=7, va="top",
           color=MUTED, bbox=dict(fc="white", ec="none", pad=0.7))
    labels = [bg if row.qualified_10gene else f"{bg}\n({int(row.n_surviving_genes)} genes)" for bg, row in e2f.iterrows()]
    labels[-1] += f"\n({e2f.iloc[-1].pair_attrition_fraction:.1%} dropout)"
    a.set(yticks=y, yticklabels=labels, xlim=(-1.80, 1.65), ylim=(-1.25, 3.83), xlabel="Allele-matched E2F shift (log₂)")
    above(a, 2, y=1.055)

    genes = ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "PSMB10", "ERAP1"]
    prot = read_table(E3, "appm_positive_control_proteomics.tsv")
    values = prot.pivot(index="background", columns="gene", values="dB").loc[COHORTS, genes]
    support = prot.pivot(index="background", columns="gene", values="supported").loc[COHORTS, genes]
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#E2E8F0")
    im = b.imshow(np.ma.masked_invalid(values.to_numpy()), cmap=cmap, aspect="auto",
                  norm=TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=4.0))
    for i, j in np.ndindex(values.shape):
        v = values.iat[i, j]
        label = "ND"
        if np.isfinite(v):
            number = f"{v:.2f}" if abs(v) < 0.1 else f"{v:.1f}"
            label = number.replace("-", "−") + ("" if support.iat[i, j] else "*")
        b.text(j, i, label, ha="center", va="center", fontsize=7.0, color="white" if v > 2.6 else "#111111")
    for edge in [3.5, 5.5, 8.5]:
        b.axvline(edge, color="white", lw=2)
        b.axvline(edge, color="#71808B", lw=0.6)
    for xx, name in [(1.5, "HLA + B2M"), (4.5, "TAP"), (7, "Immunoprot."), (9.05, "ERAP1")]:
        b.text(xx, 1.035, name, transform=b.get_xaxis_transform(), ha="center", fontsize=7)
    b.set(xticks=range(len(genes)), xticklabels=genes, yticks=range(len(COHORTS)), yticklabels=COHORTS)
    plt.setp(b.get_xticklabels(), rotation=64, ha="right", rotation_mode="anchor")
    b.tick_params(length=0, labelsize=7.0)
    cbax = panel(fig, 4.22, 0.51, 6.32, 0.555)
    cb = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=[-0.5, 0, 1, 2, 3, 4])
    cb.ax.tick_params(labelsize=7.0, pad=1.5, length=2)
    cb.ax.set_xlabel("Whole-cell protein Δlog₂", fontsize=7.4, labelpad=3)
    cb.ax.xaxis.set_label_position("top")

    weak = prot[prot.background.eq("UWB1.289") & ~prot.supported & prot.gene.isin(genes)]
    runs = prot.loc[prot.background.eq("UWB1.289"), "n0"].max()
    page_text(fig, 6.67, 3.13, f"* {weak.n0.min():.0f}–{weak.n0.max():.0f}/{runs:.0f} basal runs · ND = not detected",
              color=MUTED, ha="right")

    ratios = read_table(E3, "locus_channel_reallocation.tsv").pivot(index="background", columns="locus", values="denovo_to_baseline_ratio").loc[COHORTS]
    gains = read_table(E6, "pdo_molar_heavy_chain_stoichiometry.tsv").set_index("background").delta_molar_B_over_A_ratio.reindex(COHORTS)
    x = np.arange(len(ratios))
    for i, (locus, color) in enumerate([("HLA-A", C_GOLD), ("HLA-B", C_GREEN), ("HLA-C", C_SKY)]):
        c.bar(x+(i-1)*0.24, ratios[locus], width=0.23, color=color, label=locus)
    for xi, (gain, ratio) in enumerate(zip(gains, ratios["HLA-B"])):
        c.text(xi, 3.96, f"{gain:.2f}×" if pd.notna(gain) else "ND",
               fontsize=7.0, color=MUTED, ha="center", va="top")
        if ratio > 2:
            c.text(xi, ratios.iloc[xi].max()+0.075, f"{ratio:.2f}×", ha="center", fontsize=7.0, color=TEAL, weight="bold")
    c.axhline(1, ls="--", lw=0.8, color=C_GRAY)
    c.set(xticks=x, ylim=(0, 4.15), ylabel="New / baseline share")
    c.tick_params(axis="x", labelbottom=False)
    c.text(0.02, 1.04, r"$\Delta M_B/\Delta M_A$", transform=c.transAxes, ha="left", fontsize=10, color=MUTED)
    above(c, 3, x=0.45, y=1.17)
    siblings = read_table(E3, "same_protein_hlab_vs_hlaa_siblings.tsv").set_index("background").loc[COHORTS]
    values = siblings.mean_gene_dPep_B_minus_A
    sibling.bar(x, values, width=0.43, color=np.where(values >= 0, TEAL, C_VERM))
    sibling.axhline(0, color=INK, lw=0.65)
    for xi, v in enumerate(values):
        sibling.annotate(f"{v:+.2f}".replace("-", "−"), (xi, v), xytext=(0, 2 if v >= 0 else -2),
                         textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    sibling.set(xticks=x, xticklabels=["ITO\n57T", "ITO\n58M", "ITO\n66T", "UWB\n1.289"],
                xlim=c.get_xlim(), ylim=(-0.83, 1.80), yticks=[0, 1],
                ylabel="Same-protein\nB − A (Δlog₂)")

    motifs = read_table(E3, "proteolytic_motif_shifts_8_backgrounds.tsv")
    motifs = motifs.set_index("background").loc[COHORTS+["CRC01", "CRC04", "CRC05", "CRC08"]]
    y = np.r_[np.arange(4), np.arange(4)+5.35]
    for off, measure, qcol, color, label in [
        (-0.20, "hydro_minus_nonhydro_dPep", "hydro_bh_q", C_BLUE, "Hydrophobic C-term"),
        (0.20, "core_pro_minus_nonpro_dPep", "core_pro_bh_q", C_VERM, "P4–P7 Pro")]:
        d.barh(y+off, motifs[measure], height=0.34, color=color, label=label)
        for yi, val, q in zip(y+off, motifs[measure], motifs[qcol]):
            stars = "***" if q < 1e-4 else "*" if q < 0.05 else ""
            if measure == "core_pro_minus_nonpro_dPep" and yi > 4:
                stars = f"{val:.2f}".replace("-", "−") + stars
            if stars:
                d.annotate(stars, (val, yi), xytext=(2 if val > 0 else -2, -1.7),
                           textcoords="offset points", ha="left" if val > 0 else "right", va="center", fontsize=7.3)
    adjusted = read_table("remediation", "cleavage_adjustment.csv").query("specification == 'allele by length'")
    adjusted = adjusted.set_index("background").loc[COHORTS]
    d.scatter(adjusted.hydro_minus_nonhydro, y[:len(adjusted)]-0.20, marker="D", s=18, facecolors="none",
              edgecolors=INK, lw=1, label="Allele×len. adj.", zorder=4)
    d.axvline(0, color=C_GRAY, lw=0.7)
    d.axhline(3.69, color=C_GRAY, ls="--", lw=0.65)
    for yy, s in [(-0.88, "IFN-γ vs. control"), (4.49, "IFN-γ vs. trametinib")]:
        d.text(1.29, yy, s, color=MUTED, ha="right", va="center", fontsize=7.0)
    d.set(yticks=y, yticklabels=motifs.index, xlim=(-1.14, 1.38), ylim=(9.00, -1.28),
          xlabel="Between-motif Δlog₂ difference")
    above(d, 1, y=1.03)
    d.text(1, -0.21, "* q < 0.05     *** q < 10⁻⁴", transform=d.transAxes, ha="right",
           va="top", color=MUTED, fontsize=7.0)

    contrasts = read_table("tables", "kitagawa_oaxaca_per_contrast_35.csv")
    studies = {"Bathini2026": C_BLUE, "Chong2018": C_VERM, "Newey2019": C_GREEN,
               "Bernhardt2025": C_PURP, "Stopfer2022": C_GOLD}
    e.axhline(0, color=C_GRAY, lw=0.7, ls="--", zorder=0)
    rng = np.random.default_rng(35)
    ticks = []
    for i, (key, label) in enumerate([("IFNg", "IFN-γ"), ("MAPKi", "MAPKi")]):
        arm = contrasts.loc[contrasts.label == key].sort_values("contrast_id")
        values = 100 * arm.dw_B
        jitter = rng.permutation(np.linspace(-0.27, 0.27, len(arm)))
        e.scatter(i+jitter, values, c=arm.study.map(studies), s=19, lw=0.4, edgecolors="white", zorder=2)
        mean = values.mean()
        e.hlines(mean, i-0.32, i+0.32, color="black", lw=1.9, zorder=3)
        e.text(i, 0.97, f"{mean:+.1f} pp", transform=e.get_xaxis_transform(),
               ha="center", va="top", fontsize=7, weight="bold")
        ticks.append(f"{label}\n(n = {len(arm)})")
    e.set(xticks=[0, 1], xticklabels=ticks, xlim=(-0.55, 1.55), ylim=(-6, 21), ylabel="HLA-B share shift (pp)")
    handles = [Line2D([], [], marker="o", ls="none", color=color, ms=4, label=study)
               for study, color in studies.items()]
    above(e, 2, x=0.36, y=1.04, handles=handles)
    save_fig(fig, "fig3_inflammatory_censoring_routing")


def make_fig4() -> None:
    """Figure 6. HAP1 ligand retention and TAP2 pathway topology."""
    fig = plt.figure(figsize=(6.80, 6.65))
    a = panel(fig, 1.10, 0.29, 3.15, 3.36)
    b = panel(fig, 3.96, 0.29, 6.64, 1.68)
    e = panel(fig, 3.96, 2.42, 6.64, 3.41)
    c = panel(fig, 0.49, 4.48, 3.35, 6.13)
    d = panel(fig, 3.96, 4.48, 6.64, 6.13)
    for ax, lab, x, y in [(a, "A", 0.045, 0.07), (b, "B", 3.44, 0.07),
                          (c, "C", 0.045, 4.01), (d, "D", 3.44, 4.01), (e, "E", 3.44, 2.08)]:
        add_panel_label(ax, lab, x, y)

    ko = read_table(E4, "hap1_11ko_two_margin_summary.tsv").set_index("knockout").sort_values("overall_retention")
    names = {k: k + "-KO" + ("*" if same else "") for k, same in ko.same_acquisition_date_as_wt.items()}
    modules = {"CALR": "QC", "CANX": "QC", "SPPL3": "Glyc.", "GANAB": "QC", "ERAP1": "Trim",
               "TAP1": "TAP", "PDIA3": "PLC", "IRF2": "Reg.", "TAPBP": "PLC", "TAP2": "TAP", "B2M": "HLA-I"}
    y = np.arange(len(ko))
    a.barh(y, 100*ko.overall_retention, height=0.52, color=C_LIGHT, edgecolor="#AAB7C1", lw=0.5, label="Overall")
    for offset, label, col, color, marker in [(-0.27, "HLA-A*02:01", "ret_HLA_A0201", C_GOLD, "o"),
                                            (0, "HLA-B*40:01", "ret_HLA_B4001", C_GREEN, "s"),
                                            (0.27, "HLA-C*03:04", "ret_HLA_C0304", C_SKY, "^")]:
        a.scatter(100*ko[col], y+offset, marker=marker, color=color, edgecolors="white",
                  linewidth=0.3, s=18, label=label, zorder=3)
    a.set(yticks=y, yticklabels=[f"{names[k].replace('-KO', '')} ({modules[k]})" for k in ko.index], xlim=(-2, 115),
          ylim=(-0.7, len(ko)-0.4), xlabel="Baseline ligand retention (%)")
    handles, labels = a.get_legend_handles_labels()
    order = ["Overall", "HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"]
    a.legend([handles[labels.index(s)] for s in order], order, loc="lower right", frameon=False,
             fontsize=7.0, bbox_to_anchor=(1.0, 0.085), handlelength=1.15, handletextpad=0.4)
    arms = read_table("remediation", "assay_arm_counts.csv")
    wt = arms.query("study == 'HAP1' and condition == 'control' and modality == 'peptide'")
    batch = pd.to_datetime(str(int(wt.dates_or_years.item())), format="%Y%m%d").strftime("%b %-d, %Y")
    page_text(fig, 0.32, 3.89, f"* Same MS batch as WT ({batch})", color=MUTED)

    lengths = np.arange(8, 12)
    for key, color, marker in [("ERAP1", C_BLUE, "o"), ("TAPBP", C_VERM, "s"), ("PDIA3", C_PURP, "^"),
                               ("GANAB", C_GOLD, "D"), ("TAP1", C_GREEN, "v")]:
        vals = ko.loc[key, [f"ret_{i}mer" for i in lengths]].to_numpy(dtype=float)
        b.plot(lengths, 100*vals, marker=marker, color=color, ms=4.2, lw=1.35)
        dy = {"GANAB": 5, "TAP1": 3, "PDIA3": -2, "TAPBP": -3}.get(key, 0)
        b.annotate(f"{names[key]} {vals[-1]:.0%}", (lengths[-1], 100*vals[-1]), xytext=(6, dy),
                   textcoords="offset points", fontsize=7, color=color, ha="left", va="center")
    b.set(xticks=lengths, xticklabels=[f"{v}-mer" for v in lengths], xlim=(7.75, 12.93), ylim=(-3, 98),
          ylabel="Retention (%)")
    b.text(0.04, 0.965, f"ERAP1 loss spares 10–11-mers\n({ko.at['ERAP1','denovo_frac_10_11mer']:.0%} of de novo ligands)",
           transform=b.transAxes, va="top", color=BLUE_INK, fontsize=7)
    b.text(0.04, 0.73, "PLC / QC loss depletes 10–11-mers", transform=b.transAxes, color=MUTED, fontsize=7)

    matched = read_table(E8, "hap1_span_same_gene.csv").query("scope == 'genes_with_both'").copy()
    matched["percent"] = 100 * matched.retained / matched.baseline
    matched["knockout"] = matched.knockout.str.removesuffix("_KO")
    retained = matched.pivot(index="knockout", columns="category", values="percent").loc[["TAP1", "TAP2", "TAPBP", "ERAP1"]]
    counts = matched.set_index(["knockout", "category"])
    cats = retained.columns
    x = np.arange(len(retained))
    for off, category, color, label in [(-0.22, cats[0], C_GREEN, "Inside signal span"),
                                         (0.22, cats[1], C_GRAY, "Downstream mature")]:
        c.bar(x+off, retained[category], width=0.39, color=color, label=label)
        for xi, (key, pct) in enumerate(retained[category].items()):
            row = counts.loc[(key, category)]
            c.text(xi+off, pct+1.6, f"{pct:.0f}%\n{int(row.retained)}/{int(row.baseline)}",
                   fontsize=7, ha="center", va="bottom", linespacing=1.05)
    for xi, (inside, mature) in enumerate(retained.to_numpy()):
        height = max(inside, mature)+22
        c.plot([xi-0.22, xi-0.22, xi+0.22, xi+0.22], [height-3, height, height, height-3], color=INK, lw=0.7)
        c.text(xi, height+2.2, f"{inside-mature:+.0f} pp", color=INK, va="bottom", ha="center", fontsize=7)
    c.set(xticks=x, xticklabels=[names[k] for k in retained.index], ylim=(0, 128),
          ylabel=f"Retention in {matched.genes.unique().item()} shared genes (%)")
    above(c, 2)
    hm = read_table(E4, "hallmark50_topology_in_tap2_ko.tsv").set_index("hallmark_program")
    x, y = 100*hm.frac_signal_peptide_genes, 100*hm.gene_mean_retention
    r, p = pearsonr(x, y)
    tap1_r = json.loads((RES / E4 / "summary.json").read_text())["tap1_hallmark50_r_sigpep_vs_retention"]
    emt = read_table(E4, "tap_ko_topology_matched_reanalysis.tsv").set_index(["knockout", "program"]).loc[("TAP2", "EPITHELIAL_MESENCHYMAL_TRANSITION")]
    ols_band(d, x, y)
    d.scatter(x, y, s=18, color=C_BLUE, alpha=0.8, edgecolors="white", lw=0.35, zorder=3)
    for key, lab, color, offset in [
        ("EPITHELIAL_MESENCHYMAL_TRANSITION", "EMT", C_GREEN, (12, -9)),
        ("ANGIOGENESIS", "Angio.", C_GOLD, (-4, 9)),
        ("COAGULATION", "Coag.", C_PURP, (2, -13)),
        ("E2F_TARGETS", "E2F", C_VERM, (10, -18))]:
        xy = (x[key], y[key])
        d.scatter(*xy, s=31, color=color, edgecolors=INK, linewidth=0.55, zorder=4)
        d.annotate(lab, xy, xytext=offset, textcoords="offset points", color=INK,
                   weight="bold", fontsize=7, ha="center", va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkB=3))
    d.set(xlim=(-3, 70), ylim=(-2, 78), xlabel="Curated signal-peptide genes (%)", ylabel="TAP2-KO pathway retention (%)")
    page_text(fig, 6.64, 4.25, f"TAP2-KO r = {r:.2f} (P = {scientific_p(p)}) · TAP1-KO r = {tap1_r:.2f}",
              fontsize=7, ha="right")
    inset = d.inset_axes([0.025, 0.58, 0.71, 0.40], zorder=6)
    for spine in inset.spines.values():
        spine.set(color="#AEBCC5", lw=0.65)
    inset.set(xlim=(-7.7, 7.1), ylim=(2.62, -1.43), xticks=[], yticks=[])
    inset.text(0.50, 0.95, "TAP2-KO EMT sparing (Δlog₂)", transform=inset.transAxes,
               ha="center", va="top", fontsize=7, weight="bold")
    for yi, (label, n, val, color) in enumerate([
            ("Mismatched", emt.topology_mismatched_n, emt.topology_mismatched_mean_pair_u, C_VERM),
            ("All pairs", emt.n_surviving_pairs, emt.all_survivors_mean_pair_u, "#475569"),
            ("Matched", emt.topology_matched_n, emt.topology_matched_mean_pair_u, TEAL)]):
        inset.barh(yi, val, height=0.48, color=color)
        inset.text(-0.18, yi, f"{label} (n={int(n)})", va="center", ha="right", fontsize=7)
        inset.text(val+0.12, yi, f"{val:+.2f}", va="center", fontsize=7)

    factorial = read_table(E6, "hap1_2x2_sec61_signal_peptide_factorial.tsv").pivot(
        index=["nterm_1_35aa", "uniprot_signal_peptide"], columns="knockout", values="retention_n2_of_3")
    groups = [(True, True), (True, False), (False, True), (False, False)]
    x = np.arange(len(groups))
    for knockout, offset, color in [("TAP1", -0.19, C_BLUE), ("TAP2", 0.19, C_GOLD)]:
        bars = e.bar(x+offset, 100*factorial.loc[groups, knockout], width=0.35, color=color, label=knockout)
        e.bar_label(bars, fmt="%.0f%%", padding=1, fontsize=7)
    e.set(xticks=x, xticklabels=["N-term\n+ Sig", "N-term\nonly", "Internal\n+ Sig", "Internal\nonly"],
          ylim=(0, 106), yticks=[0, 50, 100], ylabel="Retention (%)")
    above(e, 2, y=1.02)
    save_fig(fig, "fig4_hap1_appm_gatekeepers")


def make_fig5() -> None:
    fig = plt.figure(figsize=(6.80, 6.65))
    a = panel(fig, 0.54, 0.84, 3.17, 2.64)
    b = panel(fig, 3.92, 0.84, 6.65, 2.64)
    c = panel(fig, 1.02, 4.12, 1.68, 5.77)
    logit = panel(fig, 1.88, 4.12, 2.52, 5.77)
    d = panel(fig, 3.47, 4.12, 4.89, 5.77)
    e = panel(fig, 5.18, 4.12, 6.67, 5.77)
    for ax, tag, x, y in [(a, "A", 0.045, 0.56), (b, "B", 3.48, 0.56),
                          (c, "C", 0.045, 3.36), (d, "D", 2.66, 3.36), (e, "E", 5.00, 3.36)]:
        add_panel_label(ax, tag, x, y)
    metrics = read_table(E5, "lobo_persistence_metrics.tsv")
    methods = [("Mechanistic_Censored", "Within-cohort ridge", C_BLUE, "o"),
               ("Baseline_MS_Pep0", "Baseline HLA-I MS", C_GREEN, "s"),
               ("MHCflurry_Affinity", "Predicted HLA affinity", C_GOLD, "D"),
               ("Intracellular_Prot0", "Intracellular protein", C_VERM, "v")]
    extra = ("Virtual_Prot0_plus_Aff", "Protein + affinity + motif (B only)", C_PURP, "^")
    handles = [Line2D([], [], marker=mk, color=col, lw=1.1, ms=4.5, label=name,
                      mfc="none" if mk == "s" else col) for _, name, col, mk in [*methods, extra]]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.50, 0.999),
               frameon=False, fontsize=7.3, handlelength=1.35, handletextpad=0.45)
    indexed = metrics.query("endpoint == 'retained'").set_index(["method", "held_out_background"])
    x = np.arange(len(COHORTS))
    for i, (key, _, color, mk) in enumerate(methods):
        row = indexed.loc[key].loc[COHORTS]
        a.errorbar(x+(i-1.5)*0.19, row.auroc, yerr=[row.auroc-row.auroc_ci95_low, row.auroc_ci95_high-row.auroc],
                   fmt=mk, color=color, lw=1, capsize=2, ms=4, mfc="none" if mk == "s" else color)
    rates = indexed.loc[methods[0][0]].loc[COHORTS].base_rate
    a.axhline(0.50, color=C_GRAY, ls="--", lw=0.7, zorder=0)
    a.set(xticks=x, xticklabels=[f"{bg}\n{tissue} ({p:.0%})" for bg, tissue, p in
                                zip(COHORTS, ["PDO", "PDO", "PDO", "Ovarian"], rates)],
          xlim=(-0.5, 3.6), ylim=(0.28, 0.92), ylabel="Held-out retention AUROC")

    portfolios = read_table(E5, "lobo_portfolio_curves.tsv").query("endpoint == 'high_persist'")
    curve = portfolios.groupby(["budget_K", "method"]).portfolio_success_rate.mean().unstack()
    for key, _, color, mk in [methods[1], methods[0], *methods[2:], extra]:
        b.plot(curve.index, 100*curve[key], color=color, marker=mk, lw=1.1,
               mfc="none" if mk == "s" else color, ms={"s": 6.4, "o": 3.6}.get(mk, 4),
               mew=1.35 if mk == "s" else 0.55)
    budget = 20
    top = portfolios[(portfolios.method == methods[1][0]) & (portfolios.budget_K == budget)]
    success = (top.portfolio_success_rate*top.budget_K).round().astype(int).sum()
    total = top.budget_K.sum()
    b.annotate(f"{success/total:.1%} ({success}/{total}) at K={budget}", (budget, 100*success/total),
               xytext=(budget+4, 83), ha="center", fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="-", shrinkB=3.5, lw=0.6, color=INK))
    last = curve.iloc[-1]
    b.text(54, 100*last[methods[1][0]], "Direct\nsurface MS", fontsize=7, va="center", color=TEAL)
    b.text(54, 100*last[[methods[2][0], methods[3][0], extra[0]]].mean(), "No baseline\nMS", fontsize=7, va="center", color=MUTED)
    b.set(xlim=(2, 77), xticks=[5, 10, 20, 30, 50], ylim=(0, 111),
          xlabel="Selected baseline portfolio size (K)", ylabel="High post-IFN-γ display (%)")

    coefs = read_table(E5, "simpson_paradox_coefficients.tsv").query("endpoint == 'durable'").set_index("feature")
    keys = ["aff", "locus_B", "full_detect0", "cterm_acidic", "prot0", "pep0"]
    labels = ["HLA affinity", "HLA-B locus", "All basal reps.", "Acidic C-term", "Parent protein", "Basal HLA-I MS"]
    y = np.arange(len(keys))
    for ax, col, color, header, limits, ticks in [
            (c, "within_cohort_censored_coef", C_BLUE, "Ridge\n(std. Δ)", (-0.19, 0.25), [-0.15, 0, 0.2]),
            (logit, "unstratified_pooled_logit_coef", C_VERM, "Logistic\n(log-odds)", (-0.11, 0.11), [-0.1, 0, 0.1])]:
        vals = coefs.loc[keys, col]
        ax.axhspan(-0.49, 0.49, color="#FFF3DC", zorder=0)
        ax.barh(y, vals, height=0.46, color=color)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set(ylim=(5.6, -0.6), xlim=limits, yticks=y, xticks=ticks,
               xticklabels=[f"{tick:g}".replace("-", "−") for tick in ticks])
        ax.set_yticklabels(labels if ax is c else [])
        ax.tick_params(axis="y", length=0)
        ax.text(0.5, 1.05, header, transform=ax.transAxes, ha="center", fontsize=7.2, weight="bold")
    aff = coefs.loc["aff"]
    page_text(fig, 1.40, 6.16, f"Affinity sign flip ({aff.within_cohort_censored_coef:+.2f} vs "
              f"{aff.unstratified_pooled_logit_coef:+.2f})".replace("-", "−"), ha="center", fontsize=7.3)

    endpoints = ["retained", "high_persist", "durable"]
    matrix = metrics.pivot_table(index="method", columns="endpoint", values="auroc", aggfunc="mean").loc[
        [m[0] for m in methods], endpoints]
    norm = TwoSlopeNorm(vmin=0.35, vcenter=0.50, vmax=0.95)
    cmap = LinearSegmentedColormap.from_list("soft_auroc", ["#E5A785", "#FAFAFA", "#77ACCB"])
    im = d.imshow(matrix, norm=norm, cmap=cmap, aspect="auto", interpolation="nearest")
    # Highlight both direct-MS estimates for high display, plus the leader for each endpoint.
    for i, j in np.ndindex(matrix.shape):
        v = matrix.iat[i, j]
        highlight = v == matrix.iloc[:, j].max() or (endpoints[j] == "high_persist" and i == 1)
        if highlight:
            d.add_patch(mpatches.Rectangle((j-0.48, i-0.48), 0.96, 0.96, fill=False, ec=BLUE_INK, lw=1.1))
        d.text(j, i, f"{v:.3f}", color=INK, ha="center", va="center", fontsize=8.2,
               weight="bold" if highlight else "normal")
    d.set(xticks=range(3), xticklabels=["Retained", "High\ndisplay", "Durable"],
          yticks=range(4), yticklabels=["Within-cohort\nridge", "Baseline\nHLA-I MS", "Predicted\nHLA affinity", "Intracellular\nprotein"])
    d.tick_params(length=0)
    cbax = panel(fig, 3.49, 6.20, 4.87, 6.27)
    cb = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=[0.35, 0.50, 0.75, 0.95])
    cb.set_label("Mean held-out AUROC", fontsize=7.2, labelpad=1)
    cb.ax.tick_params(labelsize=7, length=2, pad=1)

    stratified = read_table(E6, "persistence_within_pep0_terciles.tsv").query("pep0_tercile == 'Mid_Pep0'")
    columns = ["auroc_mech", "auroc_pep0", "auroc_aff", "auroc_prot0"]
    scores = stratified.set_index(["endpoint", "held_out_background"])[columns]
    colors = [method[2] for method in methods]
    for endpoint, offset, hatch in [("retained", -0.20, None), ("durable", 0.20, "////")]:
        means = scores.loc[endpoint].loc[COHORTS].mean(skipna=False)
        bars = e.barh(np.arange(4)+offset, means, height=0.33, color=colors, hatch=hatch,
                      edgecolor="white", lw=0.3)
        e.bar_label(bars, fmt="%.3f", padding=2, fontsize=7, bbox=dict(fc="white", ec="none", pad=0.35))
    e.axvline(0.50, color=INK, lw=0.8, ls="--")
    e.set(xlim=(0, 0.94), ylim=(3.5, -0.5), yticks=[], xticks=[0, 0.25, 0.5, 0.75], xlabel="Mid-tercile AUROC")
    e.legend(handles=[mpatches.Patch(fc=C_GRAY, ec="white", label="Retained"),
                      mpatches.Patch(fc=C_GRAY, ec="white", hatch="////", label="Durable")],
             loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False,
             fontsize=7, handlelength=1.0, columnspacing=0.7, handletextpad=0.3)
    save_fig(fig, "fig5_persistence_prediction")


def run(res_root: Path, fig_dir: Path) -> dict:
    global RES, FIG_DIR
    RES = Path(res_root)
    FIG_DIR = Path(fig_dir)
    make_fig1()
    make_graphical_abstract()
    make_fig_distributional()
    make_fig_anatomy_and_logos()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    manifest = {
        "figures": sorted([q.name for q in FIG_DIR.glob("*.pdf")]),
        "svg_figures": sorted([q.name for q in FIG_DIR.glob("*.svg")]),
        "png_previews": sorted([q.name for q in FIG_DIR.glob("*.png")]),
    }
    (FIG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    print(json.dumps(run(RES, FIG_DIR), indent=2))


if __name__ == "__main__":
    main()
