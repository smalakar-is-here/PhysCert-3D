#!/usr/bin/env python3
"""Publication-Grade Figure 1 Teaser for PhysCert-3D / CRC-PhysRoute (ICCV 2027 / IEEE TPAMI).

Produces a full-width (7.00 in x 2.85 in) 3-panel vector Teaser figure:
  - Panel (a): The Photometric-Inertial Paradox
  - Panel (b): CRC-PhysRoute Architecture
  - Panel (c): Formal Guarantees & FYDP-20 Real Audit

Outputs:
  - manuscript/figures/fig1_teaser.pdf  (vector PDF, Type-42 TrueType embedded fonts)
  - manuscript/figures/fig1_teaser.svg  (editable vector SVG)
  - manuscript/figures/previews/fig1_teaser.png  (300 DPI PNG preview)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Arc,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
)
import numpy as np

# ---------------------------------------------------------------------------
# Paths & Canvas Constants (ICCV / IEEE TPAMI Full-Width Teaser)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = REPO_ROOT / "manuscript" / "figures" / "fig1_teaser.pdf"
OUT_SVG = REPO_ROOT / "manuscript" / "figures" / "fig1_teaser.svg"
OUT_PNG = REPO_ROOT / "manuscript" / "figures" / "previews" / "fig1_teaser.png"

FIG_W = 7.00  # inches
FIG_H = 2.85  # inches

# Colorblind-safe Okabe-Ito palette + subtle print-safe pastels
OI = {
    "blue": "#0072B2",
    "blue_bg": "#E8F3FA",
    "vermilion": "#D55E00",
    "vermilion_dark": "#9E4400",
    "vermilion_bg": "#FDEEE6",
    "green": "#009E73",
    "green_bg": "#E5F6F0",
    "purple": "#CC79A7",
    "purple_bg": "#F7EAF1",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "sky_bg": "#ECF7FD",
    "charcoal": "#1E293B",
    "slate": "#475569",
    "slate_mid": "#94A3B8",
    "slate_bg": "#F8FAFC",
    "header_bg": "#F1F5F9",
    "border": "#CBD5E1",
    "arrow": "#2B2B2B",
    "light_gray": "#E2E8F0",
}


def configure_style() -> None:
    """Enforce ICCV / IEEE TPAMI typography and Type-42 TrueType PDF embedding."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


# ---------------------------------------------------------------------------
# Drawing Helpers
# ---------------------------------------------------------------------------


def draw_panel_frame(
    ax: plt.Axes, title: str, accent_color: str = OI["blue"]
) -> None:
    """Draw a crisp white panel container with a subtle top title bar in [0,1]x[0,1]."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    outer = FancyBboxPatch(
        (0.005, 0.008),
        0.990,
        0.984,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor="#FFFFFF",
        edgecolor=OI["border"],
        linewidth=0.95,
        zorder=1,
    )
    ax.add_patch(outer)

    header = FancyBboxPatch(
        (0.005, 0.892),
        0.990,
        0.100,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=OI["header_bg"],
        edgecolor=OI["border"],
        linewidth=0.85,
        zorder=2,
    )
    ax.add_patch(header)

    ax.add_patch(
        Rectangle(
            (0.009, 0.892),
            0.982,
            0.030,
            facecolor=OI["header_bg"],
            edgecolor="none",
            zorder=2.1,
        )
    )
    ax.plot(
        [0.008, 0.992],
        [0.892, 0.892],
        color=OI["border"],
        linewidth=0.75,
        zorder=2.5,
    )
    ax.add_patch(
        Rectangle(
            (0.024, 0.916),
            0.014,
            0.052,
            facecolor=accent_color,
            edgecolor="none",
            zorder=3,
        )
    )
    ax.text(
        0.055,
        0.942,
        title,
        fontsize=7.3,
        fontweight="bold",
        color=OI["charcoal"],
        va="center",
        ha="left",
        zorder=3.5,
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.0,
    ls: str = "-",
    rounding: float = 0.018,
    zorder: float = 4,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = OI["arrow"],
    lw: float = 1.4,
    mutation_scale: float = 8.0,
    rad: float = 0.0,
    ls: str = "-",
    zorder: float = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Panel (a): The Photometric-Inertial Paradox
# ---------------------------------------------------------------------------


def draw_mug_schematic(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    weighted: bool,
) -> tuple[float, float]:
    """Draw a crisp 2.5D cross-section mug schematic and return CoM (x, y)."""
    x0 = cx - w / 2.0
    y0 = cy - h / 2.0

    # Handle on right side (identical outer silhouette on both mugs)
    handle_outer = Arc(
        (x0 + w - 0.004, cy),
        width=w * 0.50,
        height=h * 0.50,
        angle=0,
        theta1=-85,
        theta2=85,
        edgecolor=OI["charcoal"],
        linewidth=2.2,
        zorder=3.2,
    )
    handle_inner = Arc(
        (x0 + w - 0.004, cy),
        width=w * 0.50,
        height=h * 0.50,
        angle=0,
        theta1=-85,
        theta2=85,
        edgecolor="#FFFFFF" if not weighted else OI["light_gray"],
        linewidth=0.85,
        zorder=3.3,
    )
    ax.add_patch(handle_outer)
    ax.add_patch(handle_inner)

    # Outer silhouette dashed halo (proving identical 2D silhouette)
    sil = FancyBboxPatch(
        (x0 - 0.011, y0 - 0.011),
        w + 0.022,
        h + 0.022,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="none",
        edgecolor=OI["slate"],
        linewidth=0.75,
        linestyle="--",
        alpha=0.65,
        zorder=3.0,
    )
    ax.add_patch(sil)

    # Mug body
    body_fc = OI["blue_bg"] if not weighted else "#F1F5F9"
    body = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=body_fc,
        edgecolor=OI["charcoal"],
        linewidth=1.15,
        zorder=4.0,
    )
    ax.add_patch(body)

    # Top rim ellipse
    rim = Ellipse(
        (cx, y0 + h),
        width=w * 0.96,
        height=h * 0.15,
        facecolor="#FFFFFF",
        edgecolor=OI["charcoal"],
        linewidth=1.0,
        zorder=5.0,
    )
    ax.add_patch(rim)

    if not weighted:
        # Hollow uniform thin-wall cavity
        cavity = FancyBboxPatch(
            (x0 + w * 0.14, y0 + h * 0.12),
            w * 0.72,
            h * 0.78,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor="#FFFFFF",
            edgecolor=OI["blue"],
            linewidth=0.85,
            linestyle=":",
            zorder=4.3,
        )
        ax.add_patch(cavity)
        ax.text(
            cx,
            y0 + h * 0.67,
            "Hollow",
            fontsize=5.6,
            color=OI["blue"],
            ha="center",
            va="center",
            style="italic",
            zorder=5.5,
        )
        com_x, com_y = cx, y0 + h * 0.44
        ax.plot(
            com_x,
            com_y,
            marker="*",
            markersize=7.6,
            color=OI["blue"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.45,
            zorder=7.0,
        )
    else:
        # Upper light cavity
        cavity = FancyBboxPatch(
            (x0 + w * 0.14, y0 + h * 0.46),
            w * 0.72,
            h * 0.44,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor="#FFFFFF",
            edgecolor=OI["slate"],
            linewidth=0.75,
            linestyle=":",
            zorder=4.3,
        )
        ax.add_patch(cavity)

        # Heavy weighted base with hatching for grayscale legibility
        heavy = Rectangle(
            (x0 + w * 0.04, y0 + h * 0.10),
            w * 0.92,
            h * 0.33,
            facecolor=OI["vermilion_bg"],
            edgecolor=OI["vermilion"],
            linewidth=0.9,
            hatch="////",
            zorder=4.5,
        )
        ax.add_patch(heavy)

        # Unseen / hidden bottom face band
        hidden = Rectangle(
            (x0 + w * 0.04, y0 + 0.004),
            w * 0.92,
            h * 0.092,
            facecolor="#FEE2E2",
            edgecolor=OI["vermilion"],
            linewidth=0.75,
            linestyle="--",
            zorder=4.6,
        )
        ax.add_patch(hidden)
        ax.text(
            cx,
            y0 + h * 0.68,
            "Light",
            fontsize=5.5,
            color=OI["slate"],
            ha="center",
            va="center",
            style="italic",
            zorder=5.5,
        )
        # Place "Heavy" cleanly above the CoM star so there is ZERO overlap
        ax.text(
            cx,
            y0 + h * 0.33,
            "Heavy",
            fontsize=5.3,
            fontweight="bold",
            color=OI["vermilion"],
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.08",
                facecolor="#FFFFFF",
                edgecolor="none",
                alpha=0.88,
            ),
            zorder=5.6,
        )
        com_x, com_y = cx, y0 + h * 0.17
        ax.plot(
            com_x,
            com_y,
            marker="*",
            markersize=7.8,
            color=OI["vermilion"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.45,
            zorder=7.0,
        )

    return com_x, com_y


def draw_panel_a(ax: plt.Axes) -> None:
    draw_panel_frame(ax, "(a) Photometric-Inertial Paradox", accent_color=OI["vermilion"])

    # Two mugs with generous spacing for the center equivalence badge
    com1 = draw_mug_schematic(ax, cx=0.19, cy=0.668, w=0.215, h=0.27, weighted=False)
    com2 = draw_mug_schematic(ax, cx=0.76, cy=0.668, w=0.215, h=0.27, weighted=True)

    # Labels above mugs
    ax.text(
        0.21,
        0.854,
        "Uniform / Hollow",
        fontsize=6.1,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.75,
        0.854,
        "Weighted + Hidden",
        fontsize=6.1,
        fontweight="bold",
        color=OI["vermilion"],
        ha="center",
        va="center",
        zorder=6,
    )

    # Identical silhouette equivalence pill cleanly centered in the gap [0.36, 0.63]
    draw_box(
        ax,
        0.382,
        0.708,
        0.226,
        0.098,
        facecolor=OI["slate_bg"],
        edgecolor=OI["slate"],
        lw=0.75,
        rounding=0.015,
        zorder=6,
    )
    ax.text(
        0.495,
        0.757,
        "Same 2D\nSilhouette",
        fontsize=5.3,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        linespacing=1.12,
        zorder=7,
    )

    # Horizontal reference lines for CoM vertical shift
    ax.plot(
        [com1[0] + 0.035, 0.51],
        [com1[1], com1[1]],
        color=OI["blue"],
        lw=0.85,
        ls="--",
        zorder=5.5,
    )
    ax.plot(
        [0.48, com2[0] - 0.035],
        [com2[1], com2[1]],
        color=OI["vermilion"],
        lw=0.85,
        ls="--",
        zorder=5.5,
    )
    # Double-headed vertical drift arrow
    arr_drift = FancyArrowPatch(
        (0.495, com1[1]),
        (0.495, com2[1]),
        arrowstyle="<|-|>",
        mutation_scale=6.2,
        color=OI["vermilion"],
        linewidth=1.25,
        zorder=6.5,
    )
    ax.add_patch(arr_drift)
    ax.text(
        0.495,
        0.518,
        r"$\Delta\mathrm{CoM}$",
        fontsize=6.2,
        fontweight="bold",
        color=OI["vermilion"],
        ha="center",
        va="center",
        zorder=7,
    )

    # Legend strip for CoM star
    ax.text(
        0.21,
        0.478,
        r"$\star$ True CoM (high)",
        fontsize=5.6,
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.76,
        0.478,
        r"$\star$ True CoM (low)",
        fontsize=5.6,
        color=OI["vermilion"],
        ha="center",
        va="center",
        zorder=6,
    )

    # Middle box: Verified 2D IoU blindness on real FYDP-20 cup_2x (NeuS-v6 CSV)
    draw_box(
        ax,
        0.04,
        0.282,
        0.92,
        0.160,
        facecolor=OI["slate_bg"],
        edgecolor=OI["border"],
        lw=0.85,
        rounding=0.016,
        zorder=4,
    )
    ax.text(
        0.068,
        0.414,
        "2D IoU Blindness (cup_2x, NeuS-v6)",
        fontsize=5.8,
        fontweight="bold",
        color=OI["charcoal"],
        ha="left",
        va="center",
        zorder=5,
    )

    bar_x0, bar_max_w = 0.31, 0.42
    # High Silhouette IoU bar (0.904)
    ax.text(
        0.068,
        0.362,
        "Sil. IoU",
        fontsize=5.7,
        color=OI["charcoal"],
        ha="left",
        va="center",
        zorder=5,
    )
    ax.add_patch(
        Rectangle(
            (bar_x0, 0.345),
            bar_max_w * 0.904,
            0.033,
            facecolor=OI["blue"],
            edgecolor=OI["blue"],
            linewidth=0.5,
            zorder=5,
        )
    )
    ax.text(
        bar_x0 + bar_max_w * 0.904 + 0.022,
        0.362,
        "0.904",
        fontsize=5.7,
        fontweight="bold",
        color=OI["blue"],
        ha="left",
        va="center",
        zorder=5,
    )
    # Failing Edge-F1 bar (0.611, REJ)
    ax.text(
        0.068,
        0.310,
        "Edge-F1",
        fontsize=5.7,
        color=OI["vermilion"],
        ha="left",
        va="center",
        zorder=5,
    )
    ax.add_patch(
        Rectangle(
            (bar_x0, 0.293),
            bar_max_w * 0.611,
            0.033,
            facecolor=OI["vermilion"],
            edgecolor=OI["vermilion_dark"],
            linewidth=0.6,
            hatch="////",
            zorder=5,
        )
    )
    ax.text(
        bar_x0 + bar_max_w * 0.611 + 0.022,
        0.310,
        "0.611 (REJ)",
        fontsize=5.6,
        fontweight="bold",
        color=OI["vermilion"],
        ha="left",
        va="center",
        zorder=5,
    )

    # Bottom callout: Audited VH-v4 physical discrepancies (verified FYDP-20)
    draw_box(
        ax,
        0.04,
        0.026,
        0.92,
        0.238,
        facecolor=OI["vermilion_bg"],
        edgecolor=OI["vermilion"],
        lw=1.0,
        rounding=0.016,
        zorder=4,
    )
    ax.text(
        0.068,
        0.218,
        "FYDP-20 Physical Audit Discrepancy:",
        fontsize=5.9,
        fontweight="bold",
        color=OI["vermilion"],
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        0.068,
        0.146,
        "• VH-v4: 5.22× med. vol ratio, genus=0",
        fontsize=5.6,
        color=OI["charcoal"],
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        0.068,
        0.076,
        "• CoM error up to 1.415 cm (balance-jig)",
        fontsize=5.6,
        fontweight="bold",
        color=OI["charcoal"],
        ha="left",
        va="center",
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Panel (b): CRC-PhysRoute Architecture
# ---------------------------------------------------------------------------


def draw_panel_b(ax: plt.Axes) -> None:
    draw_panel_frame(ax, "(b) CRC-PhysRoute Architecture", accent_color=OI["blue"])

    # Col 1 (Inputs & Geometry): x in [0.022, 0.314] (w=0.292)
    # Col 2 (PhysCert-3D Core):  x in [0.354, 0.654] (w=0.300)
    # Col 3 (3-Way Router):      x in [0.702, 0.974] (w=0.272)

    # ---- Column 1: Multi-View RGB -> Paradigm-Agnostic Recon -> 3-Way Closure ----
    draw_box(
        ax,
        0.022,
        0.655,
        0.292,
        0.190,
        facecolor=OI["slate_bg"],
        edgecolor=OI["slate"],
        lw=0.95,
    )
    for idx, (dx, dy) in enumerate([(0.00, 0.014), (0.010, 0.007), (0.020, 0.00)]):
        ax.add_patch(
            Rectangle(
                (0.040 + dx, 0.720 + dy),
                0.040,
                0.056,
                facecolor="#FFFFFF" if idx < 2 else OI["sky_bg"],
                edgecolor=OI["charcoal"],
                linewidth=0.75,
                zorder=5 + idx * 0.1,
            )
        )
    ax.text(
        0.200,
        0.778,
        "Multi-View",
        fontsize=6.6,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.200,
        0.715,
        "RGB Images",
        fontsize=6.5,
        color=OI["slate"],
        ha="center",
        va="center",
        zorder=6,
    )

    draw_arrow(ax, (0.168, 0.655), (0.168, 0.592), lw=1.35, mutation_scale=7.5)

    draw_box(
        ax,
        0.022,
        0.345,
        0.292,
        0.242,
        facecolor=OI["slate_bg"],
        edgecolor=OI["slate"],
        lw=0.95,
    )
    ax.text(
        0.168,
        0.535,
        "Paradigm-Agnostic",
        fontsize=6.2,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.168,
        0.478,
        "3D Reconstruction",
        fontsize=6.2,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    paradigms = [
        ("VH", 0.039, 0.408),
        ("NeuS", 0.173, 0.408),
        ("2DGS", 0.039, 0.358),
        ("DUSt3R", 0.173, 0.358),
    ]
    for label, px, py in paradigms:
        draw_box(
            ax,
            px,
            py,
            0.123,
            0.042,
            facecolor="#FFFFFF",
            edgecolor=OI["border"],
            lw=0.65,
            rounding=0.010,
            zorder=5,
        )
        ax.text(
            px + 0.0615,
            py + 0.021,
            label,
            fontsize=6.2,
            fontweight="bold",
            color=OI["slate"],
            ha="center",
            va="center",
            zorder=6,
        )

    draw_arrow(ax, (0.168, 0.345), (0.168, 0.280), lw=1.35, mutation_scale=7.5)

    draw_box(
        ax,
        0.022,
        0.045,
        0.292,
        0.230,
        facecolor=OI["blue_bg"],
        edgecolor=OI["blue"],
        lw=1.15,
    )
    ax.text(
        0.168,
        0.215,
        "3-Way Closure &",
        fontsize=6.4,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.168,
        0.155,
        "FSVR Carving",
        fontsize=6.4,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.168,
        0.088,
        r"Watertight $\mathcal{M}$",
        fontsize=6.4,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )

    # ---- Column 2: Proposed PhysCert-3D Certification Core ----
    draw_box(
        ax,
        0.346,
        0.035,
        0.316,
        0.820,
        facecolor="#FAFCFF",
        edgecolor=OI["blue"],
        lw=0.95,
        ls="--",
        rounding=0.020,
        zorder=2.8,
    )
    ax.text(
        0.504,
        0.822,
        "PhysCert-3D Core",
        fontsize=6.4,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=5,
    )

    # Arrow Col 1 (bottom) -> Col 2 (top) cleanly routed along gutter
    ax.plot(
        [0.314, 0.331, 0.331],
        [0.160, 0.160, 0.635],
        color=OI["arrow"],
        linewidth=1.4,
        zorder=6,
    )
    draw_arrow(ax, (0.331, 0.635), (0.357, 0.635), lw=1.4, mutation_scale=7.5)

    # Box 2.1: Test-Time Uncertainty Score u(M)
    draw_box(
        ax,
        0.358,
        0.490,
        0.292,
        0.285,
        facecolor=OI["blue_bg"],
        edgecolor=OI["blue"],
        lw=1.15,
    )
    ax.text(
        0.504,
        0.720,
        "Test-Time",
        fontsize=6.4,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.504,
        0.662,
        "Uncertainty Score",
        fontsize=6.3,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    draw_box(
        ax,
        0.429,
        0.568,
        0.150,
        0.062,
        facecolor="#FFFFFF",
        edgecolor=OI["blue"],
        lw=0.85,
        rounding=0.012,
        zorder=5,
    )
    ax.text(
        0.504,
        0.599,
        r"$u(\mathcal{M})$",
        fontsize=7.0,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.504,
        0.525,
        "Geom · Visib · Closure",
        fontsize=6.1,
        color=OI["slate"],
        ha="center",
        va="center",
        zorder=6,
    )

    draw_arrow(ax, (0.504, 0.490), (0.504, 0.398), lw=1.45, mutation_scale=8.0)

    # Box 2.2: Split-Conformal Risk Control (Theorem 2)
    draw_box(
        ax,
        0.358,
        0.065,
        0.292,
        0.328,
        facecolor=OI["purple_bg"],
        edgecolor=OI["purple"],
        lw=1.15,
    )
    ax.text(
        0.504,
        0.340,
        "Split-Conformal",
        fontsize=6.4,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.504,
        0.280,
        "Risk Control",
        fontsize=6.4,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    draw_box(
        ax,
        0.400,
        0.170,
        0.208,
        0.076,
        facecolor="#FFFFFF",
        edgecolor=OI["purple"],
        lw=0.85,
        rounding=0.012,
        zorder=5,
    )
    ax.text(
        0.504,
        0.208,
        r"$\hat{\lambda}_\alpha$ (Thm. 2)",
        fontsize=6.5,
        fontweight="bold",
        color=OI["purple"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.504,
        0.112,
        r"Calibrated at risk $\alpha$",
        fontsize=6.4,
        color=OI["slate"],
        ha="center",
        va="center",
        zorder=6,
    )

    # ---- Column 3: 3-Way Certified Router ----
    ax.text(
        0.836,
        0.838,
        "3-Way Certified Router",
        fontsize=6.0,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )

    spine_x = 0.675
    ax.plot(
        [0.650, spine_x],
        [0.230, 0.230],
        color=OI["arrow"],
        linewidth=1.4,
        zorder=6,
    )
    ax.plot(
        [spine_x, spine_x],
        [0.155, 0.690],
        color=OI["arrow"],
        linewidth=1.4,
        zorder=6,
    )

    # Mode 1: REJECT
    draw_arrow(
        ax,
        (spine_x, 0.690),
        (0.691, 0.690),
        color=OI["vermilion"],
        lw=1.45,
        mutation_scale=7.5,
    )
    draw_box(
        ax,
        0.692,
        0.585,
        0.288,
        0.210,
        facecolor=OI["vermilion_bg"],
        edgecolor=OI["vermilion"],
        lw=1.15,
    )
    ax.text(
        0.838,
        0.735,
        "REJECT",
        fontsize=6.8,
        fontweight="bold",
        color=OI["vermilion"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.672,
        r"$S_{\mathrm{geom}}(\mathcal{M}) \geq \hat{\lambda}_\alpha$",
        fontsize=6.7,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.620,
        "Gate Unsafe Recon",
        fontsize=6.3,
        color=OI["slate"],
        ha="center",
        va="center",
        zorder=6,
    )

    # Mode 2: MODE A
    draw_arrow(
        ax,
        (spine_x, 0.422),
        (0.691, 0.422),
        color=OI["green"],
        lw=1.45,
        mutation_scale=7.5,
    )
    draw_box(
        ax,
        0.692,
        0.317,
        0.288,
        0.210,
        facecolor=OI["green_bg"],
        edgecolor=OI["green"],
        lw=1.15,
    )
    ax.text(
        0.838,
        0.470,
        "MODE A",
        fontsize=6.8,
        fontweight="bold",
        color=OI["green"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.408,
        "Uniform CoM /",
        fontsize=6.4,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.355,
        "Inertia Tensor",
        fontsize=6.4,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )

    # Mode 3: MODE B1
    draw_arrow(
        ax,
        (spine_x, 0.155),
        (0.691, 0.155),
        color=OI["blue"],
        lw=1.45,
        mutation_scale=7.5,
    )
    draw_box(
        ax,
        0.692,
        0.050,
        0.288,
        0.210,
        facecolor=OI["blue_bg"],
        edgecolor=OI["blue"],
        lw=1.15,
    )
    ax.text(
        0.838,
        0.203,
        "MODE B1",
        fontsize=6.8,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.140,
        "VLM Heterogeneous",
        fontsize=6.1,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        0.838,
        0.088,
        "Density",
        fontsize=6.3,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=6,
    )


# ---------------------------------------------------------------------------
# Panel (c): Formal Guarantees & FYDP-20 Real Audit
# ---------------------------------------------------------------------------


def draw_panel_c(fig: plt.Figure, ax: plt.Axes, panel_rect: list[float]) -> None:
    draw_panel_frame(ax, "(c) Formal Guarantees", accent_color=OI["green"])

    # ---- Top Callout: Theorem 1 Exact Formula ----
    draw_box(
        ax,
        0.04,
        0.715,
        0.92,
        0.152,
        facecolor=OI["blue_bg"],
        edgecolor=OI["blue"],
        lw=0.95,
        rounding=0.015,
        zorder=4,
    )
    ax.text(
        0.50,
        0.835,
        "Thm. 1 (Sharp Minimax CoM Bound)",
        fontsize=5.8,
        fontweight="bold",
        color=OI["blue"],
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        0.50,
        0.762,
        r"$\frac{\eta}{1-\eta}R_{\mathcal{V}} + \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}D_{\mathcal{V}}$",
        fontsize=7.3,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=5,
    )

    # ---- Middle Inset Plot: Theorem 1 Bound Curves ----
    px, py, pw, ph = panel_rect
    sub_rect = [
        px + pw * 0.22,
        py + ph * 0.435,
        pw * 0.72,
        ph * 0.245,
    ]
    ax_plot = fig.add_axes(sub_rect)
    ax_plot.set_facecolor("#FFFFFF")

    eta = np.linspace(0.0, 0.32, 120)
    b_k1 = eta / (1.0 - eta)
    b_k4 = eta / (1.0 - eta) + 2.0 * ((np.sqrt(4.0) - 1.0) / (np.sqrt(4.0) + 1.0))

    ax_plot.fill_between(
        eta, 0.0, b_k1, color=OI["green_bg"], alpha=0.65, zorder=1
    )
    ax_plot.plot(
        eta,
        b_k1,
        color=OI["green"],
        lw=1.5,
        ls="-",
        label=r"$\kappa=1$ (Unif.)",
        zorder=3,
    )
    ax_plot.plot(
        eta,
        b_k4,
        color=OI["blue"],
        lw=1.5,
        ls="--",
        label=r"$\kappa=4$ (Multi)",
        zorder=3,
    )

    ax_plot.set_xlim(0.0, 0.32)
    ax_plot.set_ylim(0.0, 1.25)
    ax_plot.set_xticks([0.0, 0.15, 0.30])
    ax_plot.set_xticklabels(["0", "0.15", "0.30"], fontsize=5.6)
    ax_plot.set_yticks([0.0, 0.5, 1.0])
    ax_plot.set_yticklabels(["0", "0.5", "1.0"], fontsize=5.6)
    ax_plot.set_xlabel(r"Hidden mass $\eta$", fontsize=5.8, labelpad=1.2)
    ax_plot.set_ylabel(r"Bound $/ R_{\mathcal{V}}$", fontsize=5.8, labelpad=1.4)
    ax_plot.spines["top"].set_visible(False)
    ax_plot.spines["right"].set_visible(False)
    ax_plot.spines["left"].set_linewidth(0.7)
    ax_plot.spines["bottom"].set_linewidth(0.7)
    ax_plot.tick_params(length=2.2, width=0.65, pad=1.5)
    ax_plot.grid(True, linestyle=":", alpha=0.35, linewidth=0.5)
    ax_plot.legend(
        loc="upper left",
        fontsize=5.2,
        frameon=True,
        framealpha=0.92,
        edgecolor=OI["border"],
        handlelength=1.4,
        borderpad=0.25,
        labelspacing=0.18,
    )

    # ---- Theorem 2 CRC-PhysRoute Guarantee Pill ----
    draw_box(
        ax,
        0.04,
        0.215,
        0.92,
        0.132,
        facecolor=OI["purple_bg"],
        edgecolor=OI["purple"],
        lw=0.95,
        rounding=0.015,
        zorder=4,
    )
    ax.text(
        0.50,
        0.315,
        "Thm. 2: CRC-PhysRoute (Risk ≤ α)",
        fontsize=5.65,
        fontweight="bold",
        color=OI["purple"],
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        0.50,
        0.252,
        r"$\mathbb{E}[\ell \cdot \mathbf{1}\{\mathcal{A}(\hat{\lambda}_\alpha)\}] \leq \alpha$",
        fontsize=6.9,
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=5,
    )

    # ---- Bottom Real FYDP-20 NeuS-v6 Heuristic Audit (distinct from CRC) ----
    draw_box(
        ax,
        0.04,
        0.028,
        0.92,
        0.164,
        facecolor=OI["slate_bg"],
        edgecolor=OI["border"],
        lw=0.85,
        rounding=0.015,
        zorder=4,
    )
    ax.text(
        0.50,
        0.164,
        "NeuS-v6 Heuristic Audit (n = 20)",
        fontsize=5.75,
        fontweight="bold",
        color=OI["charcoal"],
        ha="center",
        va="center",
        zorder=5,
    )

    # Stacked horizontal audit bar: 16/20 Pass | 4/20 Fail (NOT CRC Certified)
    bx, by, bw, bh = 0.08, 0.088, 0.84, 0.048
    w_cert = bw * (16.0 / 20.0)
    w_gate = bw * (4.0 / 20.0)
    ax.add_patch(
        Rectangle(
            (bx, by),
            w_cert,
            bh,
            facecolor=OI["green"],
            edgecolor="#FFFFFF",
            linewidth=0.7,
            zorder=5,
        )
    )
    ax.add_patch(
        Rectangle(
            (bx + w_cert, by),
            w_gate,
            bh,
            facecolor=OI["vermilion"],
            edgecolor=OI["vermilion_dark"],
            linewidth=0.6,
            hatch="///",
            zorder=5,
        )
    )
    ax.text(
        bx + w_cert / 2.0,
        by + bh / 2.0,
        "16/20 Pass",
        fontsize=5.6,
        fontweight="bold",
        color="#FFFFFF",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        bx + w_cert + w_gate / 2.0,
        by + bh / 2.0,
        "4/20",
        fontsize=5.3,
        fontweight="bold",
        color="#FFFFFF",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.08",
            facecolor=OI["vermilion"],
            edgecolor="none",
        ),
        zorder=6,
    )
    ax.text(
        0.50,
        0.054,
        "4/20 fail 4-gate filter (CRC: Phase 3)",
        fontsize=5.35,
        fontweight="bold",
        color=OI["vermilion"],
        ha="center",
        va="center",
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Main Composition
# ---------------------------------------------------------------------------


def build_figure() -> None:
    configure_style()

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")

    margin_x = 0.05 / FIG_W
    gap_x = 0.08 / FIG_W
    margin_y = 0.05 / FIG_H
    panel_h = (FIG_H - 0.10) / FIG_H

    wa = 1.94 / FIG_W
    wb = 3.00 / FIG_W
    wc = 1.80 / FIG_W  # 0.05 + 1.94 + 0.08 + 3.00 + 0.08 + 1.80 + 0.05 = 7.00 in

    rect_a = [margin_x, margin_y, wa, panel_h]
    rect_b = [margin_x + wa + gap_x, margin_y, wb, panel_h]
    rect_c = [margin_x + wa + gap_x + wb + gap_x, margin_y, wc, panel_h]

    ax_a = fig.add_axes(rect_a)
    ax_b = fig.add_axes(rect_b)
    ax_c = fig.add_axes(rect_c)

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(fig, ax_c, rect_c)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(OUT_PDF, format="pdf", dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_SVG, format="svg", facecolor="#FFFFFF")
    fig.savefig(OUT_PNG, format="png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved SVG: {OUT_SVG}")
    print(f"Saved PNG: {OUT_PNG}")


if __name__ == "__main__":
    build_figure()
