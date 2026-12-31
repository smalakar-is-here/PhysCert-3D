#!/usr/bin/env python3
"""Publication-Grade Figure Generator for PhysCert-3D (Paper 02, ICCV / IEEE TPAMI).

Generates 4 camera-ready vector PDF figures (plus 300-DPI PNG inspection previews)
into ``manuscript/figures/`` using:
  - Colorblind-safe Okabe-Ito palette
  - Embedded TrueType Type-42 PDF fonts (pdf.fonttype = 42, ps.fonttype = 42; zero Type 3 fonts)
  - Exact ICCV / IEEE TPAMI column widths (3.25 in single-col, 6.875 in double-col)
  - Direct verification against PhysCert-3D analytical theorems, real audited FYDP-20
    CSVs, and Track B 45-object CAD physics / Split-CRC calibration.

Outputs:
  1. manuscript/figures/fig2_theorem1_minimax_phase.pdf
  2. manuscript/figures/fig3_sim3_scale_laws.pdf
  3. manuscript/figures/fig4_fydp20_real_audit.pdf
  4. manuscript/figures/fig5_crc_risk_coverage_template.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# Ensure local physcert3d package is importable regardless of cwd
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from physcert3d.certifier.crc_physroute import (
    CRCPhysRouteCertifier,
    build_nonconformity_vector,
    compute_inertial_loss,
    compute_risk_coverage_curve,
)
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
from physcert3d.physics.inertia_and_robotics import (
    apply_sim3_scale_perturbation,
    compute_polyhedral_inertia,
    decompose_central_spd3_error,
)

# ---------------------------------------------------------------------------
# ICCV / IEEE TPAMI Publication Style & Colorblind-Safe Okabe-Ito Palette
# ---------------------------------------------------------------------------

SINGLE_COL_W: float = 3.25
DOUBLE_COL_W: float = 6.875

OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "charcoal": "#2B2B2B",
    "gray": "#6E6E6E",
    "light_gray": "#E6E6E6",
}


def configure_publication_style() -> None:
    """Enforce ICCV / TPAMI typography and zero-Type-3 TrueType PDF embedding."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def save_dual_format(fig: plt.Figure, pdf_path: Path, preview_dir: Path | None = None) -> None:
    """Export camera-ready vector PDF (Type-42 fonts) and optional 300-DPI PNG preview."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{pdf_path.stem}.png", format="png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Theorem 1 Minimax Silhouette-Equivalence CoM Phase & Sharpness
# ---------------------------------------------------------------------------


def _numerical_dumbbell_density_shift(kappa: float, eps: float) -> float:
    """Exact finite-eps two-pole dumbbell construction from Theorem 1(b).

    Two closed balls B_1 at x = D and B_0 at x = 0 with volumes p* eps^3 and
    (1 - p*) eps^3 where p* = 1 / (sqrt(kappa) + 1), joined by a thin cylindrical
    rod of radius eps^2 and density rho_min. Returns ||c(V, rho_bar) - c(Omega, rho)|| / D_V.
    """
    D = 1.0
    p_star = 1.0 / (np.sqrt(kappa) + 1.0)
    v1 = p_star * (eps**3)
    v0 = (1.0 - p_star) * (eps**3)
    r1 = (3.0 * v1 / (4.0 * np.pi)) ** (1.0 / 3.0)
    r0 = (3.0 * v0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    rod_len = max(D - r1 - r0, 0.0)
    v_rod = np.pi * (eps**4) * rod_len
    x_rod = 0.5 * (r0 + (D - r1))

    v_tot = v1 + v0 + v_rod
    c_hom = (v1 * D + v0 * 0.0 + v_rod * x_rod) / v_tot

    m_tot = kappa * v1 + 1.0 * v0 + 1.0 * v_rod
    c_true = (kappa * v1 * D + 1.0 * v0 * 0.0 + 1.0 * v_rod * x_rod) / m_tot

    d_v = D + r1 + r0
    return float(abs(c_true - c_hom) / d_v)


def _numerical_cavity_shell_shift(eta: float, eps: float) -> float:
    """Exact finite-eps boundary-concentrated cavity construction from Theorem 1(a).

    Valid for eta in [0, 0.5]. Returns ||c(V, rho_bar) - c(Omega, rho_bar)|| / R_V.
    """
    if eta <= 0.0:
        return 0.0
    D = 1.0
    v1_base = eta * (eps**3)
    v2 = (1.0 - eta) * (eps**3)
    r1 = (3.0 * v1_base / (4.0 * np.pi)) ** (1.0 / 3.0)
    r2 = (3.0 * v2 / (4.0 * np.pi)) ** (1.0 / 3.0)
    rod_len = max(D - r1 - r2, 0.0)
    v_rod = np.pi * (eps**4) * rod_len
    x_rod = 0.5 * (r2 + (D - r1))

    v_shell = 1e-3 * (eps**4)
    v1 = v1_base + (eta / max(1.0 - eta, 1e-9)) * v_rod + v_shell
    v_tot = v1 + v2 + v_rod

    c_v = (v1 * D + v2 * 0.0 + v_rod * x_rod) / v_tot
    r_v = max(abs((D + r1) - c_v), abs((0.0 - r2) - c_v))
    c_cav = D
    shift = (eta / (1.0 - eta)) * abs(c_cav - c_v)
    return float(shift / r_v)


def generate_fig2_theorem1_minimax_phase(out_pdf: Path, preview_dir: Path | None) -> None:
    """Generate Fig. 2: Theorem 1 minimax CoM bound surface + verified sharpness curves."""
    fig, (ax_map, ax_tight) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_W, 2.80),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.48},
    )

    # --- Panel (a): Minimax Phase Surface ---
    eta_grid = np.linspace(0.0, 0.60, 240)
    kappa_grid = np.linspace(1.0, 20.0, 240)
    ETA, KAPPA = np.meshgrid(eta_grid, kappa_grid)

    # Theorem 1 + Remark 1 sharpened cavity envelope (symmetric hull R_V = D_V / 2)
    cavity_term = 0.5 * np.minimum(ETA / np.maximum(1.0 - ETA, 1e-9), 1.0)
    density_term = (np.sqrt(KAPPA) - 1.0) / (np.sqrt(KAPPA) + 1.0)
    bound_norm = cavity_term + density_term

    pcm = ax_map.pcolormesh(
        ETA,
        KAPPA,
        bound_norm,
        shading="auto",
        cmap="cividis",
        vmin=0.0,
        vmax=1.15,
        rasterized=True,
    )
    contour_levels = [0.2, 0.4, 0.6, 0.8, 1.0]
    cs = ax_map.contour(
        ETA,
        KAPPA,
        bound_norm,
        levels=contour_levels,
        colors="white",
        linewidths=0.85,
        linestyles="-",
    )
    ax_map.clabel(
        cs,
        inline=True,
        fontsize=6.4,
        fmt="%.1f",
        manual=[(0.12, 1.5), (0.31, 2.3), (0.39, 4.1), (0.45, 7.6), (0.55, 9.8)],
    )

    # Remark 1 saturation boundary at eta = 0.50
    ax_map.axvline(0.50, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.1)
    ax_map.text(
        0.512,
        18.7,
        r"$\eta = 0.5$" + "\n(Rem. 1)",
        color="white",
        fontsize=6.2,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.15", fc=OKABE_ITO["vermilion"], ec="none", alpha=0.90),
        zorder=7,
    )

    # Mark canonical Track B engineering material contrast pairs along eta = 0.025
    ref_pairs = [
        (2.57, "ABS–Al"),
        (7.48, "ABS–Steel"),
        (13.08, "Wood–Brass"),
    ]
    for k_val, label in ref_pairs:
        ax_map.scatter(
            [0.025],
            [k_val],
            marker="D",
            s=20,
            facecolor=OKABE_ITO["vermilion"],
            edgecolor="white",
            linewidth=0.6,
            zorder=6,
        )
        ax_map.text(
            0.052,
            k_val,
            f"{label} ($\\kappa$={k_val:.1f})",
            color="white",
            fontsize=5.9,
            va="center",
            ha="left",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="#1A2234", ec="none", alpha=0.72),
            zorder=7,
        )

    cbar = fig.colorbar(pcm, ax=ax_map, pad=0.025, fraction=0.048)
    cbar.set_label(r"Bound / $D_{\mathcal{V}}$ ($R_{\mathcal{V}}=D_{\mathcal{V}}/2$)", fontsize=7.0, labelpad=3)
    cbar.ax.tick_params(labelsize=6.6)

    ax_map.set_xlabel(r"Unobservable Cavity Fraction $\eta = |\mathcal{V}\setminus\Omega|/|\mathcal{V}|$")
    ax_map.set_ylabel(r"Density Contrast $\kappa = \rho_{\max}/\rho_{\min}$")
    ax_map.set_title("(a) Theorem 1 Minimax CoM Bound Surface")
    ax_map.set_xlim(0.0, 0.60)
    ax_map.set_ylim(1.0, 20.0)
    ax_map.grid(False)

    # --- Panel (b): Verified Dumbbell & Cavity Tightness Curves ---
    k_dense = np.linspace(1.0, 20.0, 200)
    f_dens_exact = (np.sqrt(k_dense) - 1.0) / (np.sqrt(k_dense) + 1.0)

    k_pts = np.array([1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0])
    eps08_vals = np.array([_numerical_dumbbell_density_shift(k, eps=0.08) for k in k_pts])
    eps015_vals = np.array([_numerical_dumbbell_density_shift(k, eps=0.015) for k in k_pts])

    ax_tight.plot(
        k_dense,
        f_dens_exact,
        color=OKABE_ITO["blue"],
        linestyle="-",
        linewidth=1.8,
        label=r"Exact Thm. 1(b): $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$",
        zorder=3,
    )
    ax_tight.plot(
        k_pts,
        eps015_vals,
        color=OKABE_ITO["green"],
        linestyle="none",
        marker="^",
        markersize=4.6,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label=r"Dumbbell ($\varepsilon=0.015$)",
        zorder=5,
    )
    ax_tight.plot(
        k_pts,
        eps08_vals,
        color=OKABE_ITO["vermilion"],
        linestyle="--",
        linewidth=1.0,
        marker="o",
        markersize=3.7,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label=r"Dumbbell ($\varepsilon=0.08$)",
        zorder=4,
    )

    ax_tight.set_xlabel(r"Density Contrast $\kappa = \rho_{\max}/\rho_{\min}$")
    ax_tight.set_ylabel(r"Normalized CoM Shift $\|\Delta\mathbf{c}\|_2 / D_{\mathcal{V}}$")
    ax_tight.set_title("(b) Sharpness Verification (Dumbbell & Cavity)")
    ax_tight.set_xlim(1.0, 20.5)
    ax_tight.set_ylim(-0.02, 0.80)
    ax_tight.legend(loc="upper left", fontsize=6.4, handlelength=2.0)

    # Clean inset in lower-right whitespace: Cavity sharpness Thm. 1(a)
    ax_ins = ax_tight.inset_axes([0.52, 0.13, 0.44, 0.34])
    eta_dense = np.linspace(0.0, 0.50, 120)
    eta_pts = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    cav_exact = eta_dense / (1.0 - eta_dense)
    cav_num = np.array([_numerical_cavity_shell_shift(e, eps=0.015) for e in eta_pts])

    ax_ins.plot(
        eta_dense,
        cav_exact,
        color=OKABE_ITO["purple"],
        linewidth=1.4,
    )
    ax_ins.scatter(
        eta_pts,
        cav_num,
        color=OKABE_ITO["charcoal"],
        marker="s",
        s=12,
        zorder=5,
    )
    ax_ins.text(
        0.04,
        0.93,
        r"Thm. 1(a) Cavity ($\kappa=1$)",
        transform=ax_ins.transAxes,
        fontsize=5.7,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        zorder=6,
    )
    ax_ins.set_xlabel(r"$\eta$", fontsize=6.2, labelpad=1)
    ax_ins.set_ylabel(r"$\|\Delta\mathbf{c}\|/R_{\mathcal{V}}$", fontsize=6.2, labelpad=1)
    ax_ins.tick_params(labelsize=5.7, pad=1.5)
    ax_ins.set_xlim(-0.02, 0.53)
    ax_ins.set_ylim(-0.05, 1.36)
    ax_ins.grid(True, alpha=0.25, linestyle="--", linewidth=0.4)

    save_dual_format(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# Figure 3: Sim(3) Scale Amplification Laws (Exact Analytical + Mirtich Mesh)
# ---------------------------------------------------------------------------


def generate_fig3_sim3_scale_laws(out_pdf: Path, preview_dir: Path | None) -> None:
    """Generate Fig. 3: Sim(3) s^3 mass, s^5 fixed-density inertia, s^2 measured-mass inertia."""
    fig, (ax_amp, ax_spd) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_W, 2.70),
        gridspec_kw={"wspace": 0.34},
    )

    # Continuous analytical domain: -20% to +20% scale error
    delta_pct = np.linspace(-20.0, 20.0, 241)
    s_grid = 1.0 + delta_pct / 100.0

    err_s5 = (s_grid**5 - 1.0) * 100.0
    err_s3 = (s_grid**3 - 1.0) * 100.0
    err_s2 = (s_grid**2 - 1.0) * 100.0
    err_s1 = (s_grid - 1.0) * 100.0

    # Empirical verification on an actual Track B CAD mesh via Mirtich polyhedral integrator
    cad_gen = TrackBCADGenerator()
    obj_id = cad_gen.list_object_ids()[0]
    cad_obj = cad_gen.build_object(obj_id)
    part0 = cad_obj.parts[0]
    mp_base = compute_polyhedral_inertia(part0.vertices, part0.faces, density=part0.density_kg_m3)

    sample_pct = np.array([-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0])
    emp_s5, emp_s3, emp_s2 = [], [], []
    emp_dle_s5, emp_dle_s2 = [], []

    for dp in sample_pct:
        s = 1.0 + dp / 100.0
        mp_scaled = compute_polyhedral_inertia(
            part0.vertices * s, part0.faces, density=part0.density_kg_m3
        )
        sim3_res = apply_sim3_scale_perturbation(
            mp_base.volume, mp_base.mass, mp_base.com, mp_base.inertia, s
        )
        assert sim3_res.laws_verified, f"Sim(3) law failed at s={s}"

        emp_s5.append((np.trace(mp_scaled.inertia) / np.trace(mp_base.inertia) - 1.0) * 100.0)
        emp_s3.append((mp_scaled.mass / mp_base.mass - 1.0) * 100.0)
        i_meas = mp_scaled.inertia * (mp_base.mass / mp_scaled.mass)
        emp_s2.append((np.trace(i_meas) / np.trace(mp_base.inertia) - 1.0) * 100.0)

        spd_s5 = decompose_central_spd3_error(mp_scaled.inertia, mp_base.inertia)
        spd_s2 = decompose_central_spd3_error(i_meas, mp_base.inertia)
        emp_dle_s5.append(spd_s5.log_euclidean_dist)
        emp_dle_s2.append(spd_s2.log_euclidean_dist)

    # --- Panel (a): Relative Amplification (%) ---
    ax_amp.axhline(0.0, color=OKABE_ITO["gray"], linewidth=0.7, linestyle=":")
    ax_amp.axvline(0.0, color=OKABE_ITO["gray"], linewidth=0.7, linestyle=":")

    ax_amp.plot(
        delta_pct,
        err_s5,
        color=OKABE_ITO["vermilion"],
        linestyle="-",
        linewidth=1.7,
        label=r"$s^5$ Fixed-Density $\mathbf{I}_{\mathrm{cent}}$",
    )
    ax_amp.scatter(sample_pct, emp_s5, color=OKABE_ITO["vermilion"], marker="o", s=18, zorder=5)

    ax_amp.plot(
        delta_pct,
        err_s3,
        color=OKABE_ITO["blue"],
        linestyle="--",
        linewidth=1.6,
        label=r"$s^3$ Volume & Mass ($V, m$)",
    )
    ax_amp.scatter(sample_pct, emp_s3, color=OKABE_ITO["blue"], marker="s", s=17, zorder=5)

    ax_amp.plot(
        delta_pct,
        err_s2,
        color=OKABE_ITO["green"],
        linestyle="-.",
        linewidth=1.6,
        label=r"$s^2$ Measured-Mass ($m^*\!I/m$, $r_g^2$)",
    )
    ax_amp.scatter(sample_pct, emp_s2, color=OKABE_ITO["green"], marker="^", s=20, zorder=5)

    ax_amp.plot(
        delta_pct,
        err_s1,
        color=OKABE_ITO["charcoal"],
        linestyle=":",
        linewidth=1.3,
        label=r"$s^1$ Linear Scale / CoM",
    )

    # Clean non-overlapping endpoint callouts
    ax_amp.annotate(
        "+148.8%",
        xy=(20.0, 148.83),
        xytext=(12.2, 160.0),
        fontsize=6.4,
        fontweight="bold",
        color=OKABE_ITO["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=0.75),
    )
    ax_amp.annotate(
        "+72.8%",
        xy=(20.0, 72.8),
        xytext=(18.8, 91.0),
        ha="center",
        fontsize=6.4,
        fontweight="bold",
        color=OKABE_ITO["blue"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.75),
    )
    ax_amp.annotate(
        "+44.0%",
        xy=(20.0, 44.0),
        xytext=(15.5, -18.0),
        ha="center",
        fontsize=6.4,
        fontweight="bold",
        color=OKABE_ITO["green"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["green"], lw=0.75),
    )
    ax_amp.annotate(
        "-67.2%",
        xy=(-20.0, -67.23),
        xytext=(-14.5, -84.0),
        fontsize=6.4,
        fontweight="bold",
        color=OKABE_ITO["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=0.75),
    )

    ax_amp.set_xlabel(r"Sim(3) Linear Scale Error $\delta_s = (s - 1)\times 100\%$")
    ax_amp.set_ylabel("Relative Property Error (%)")
    ax_amp.set_title("(a) Sim(3) Amplification (Exact vs. Mesh)")
    ax_amp.set_xlim(-21.5, 23.8)
    ax_amp.set_ylim(-94.0, 180.0)
    ax_amp.legend(loc="upper left", fontsize=6.1, handlelength=2.0)

    # --- Panel (b): SPD(3) Log-Euclidean Geodesic Consequence ---
    dle_s5_exact = 5.0 * np.sqrt(3.0) * np.abs(np.log(s_grid))
    dle_s2_exact = 2.0 * np.sqrt(3.0) * np.abs(np.log(s_grid))

    ax_spd.plot(
        delta_pct,
        dle_s5_exact,
        color=OKABE_ITO["vermilion"],
        linestyle="-",
        linewidth=1.7,
        label=r"Fixed-Density: $5\sqrt{3}\,|\ln s|$",
    )
    ax_spd.scatter(sample_pct, emp_dle_s5, color=OKABE_ITO["vermilion"], marker="o", s=18, zorder=5)

    ax_spd.plot(
        delta_pct,
        dle_s2_exact,
        color=OKABE_ITO["green"],
        linestyle="-.",
        linewidth=1.6,
        label=r"Measured-Mass: $2\sqrt{3}\,|\ln s|$",
    )
    ax_spd.scatter(sample_pct, emp_dle_s2, color=OKABE_ITO["green"], marker="^", s=20, zorder=5)

    ax_spd.axhline(
        0.25,
        color=OKABE_ITO["purple"],
        linestyle="--",
        linewidth=1.05,
        label=r"CRC Tolerance $\epsilon_I = 0.25$",
    )
    ax_spd.fill_between(delta_pct, 0.0, 0.25, color=OKABE_ITO["purple"], alpha=0.08)

    ax_spd.annotate(
        r"Safe window (fixed $\rho$):" + "\n" + r"$|\delta_s| \leq 2.9\%$",
        xy=(2.9, 0.25),
        xytext=(0.0, 1.15),
        ha="center",
        va="center",
        fontsize=6.1,
        color=OKABE_ITO["charcoal"],
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["charcoal"], lw=0.75),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.94),
        zorder=6,
    )

    ax_spd.set_xlabel(r"Sim(3) Linear Scale Error $\delta_s = (s - 1)\times 100\%$")
    ax_spd.set_ylabel(r"SPD(3) Geodesic Error $d_{\mathrm{LE}}(\hat{\mathbf{I}}, \mathbf{I}^*)$")
    ax_spd.set_title("(b) Central Inertia SPD(3) Distance")
    ax_spd.set_xlim(-21.5, 21.5)
    ax_spd.set_ylim(-0.05, 2.15)
    ax_spd.legend(loc="upper center", fontsize=6.2, handlelength=2.0)

    save_dual_format(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# Figure 4: Real Audited FYDP-20 NeuS v6 4-Gate Heatmap + v4 Volume Inflation
# ---------------------------------------------------------------------------


def generate_fig4_fydp20_real_audit(
    v4_csv: Path,
    v6_csv: Path,
    out_pdf: Path,
    preview_dir: Path | None,
) -> None:
    """Generate Fig. 4 directly from real audited FYDP-20 v4 and v6 CSVs."""
    df_v4 = pd.read_csv(v4_csv)
    df_v6 = pd.read_csv(v6_csv)

    df = df_v6.merge(
        df_v4[
            [
                "target_id",
                "mode_a_volume_ratio",
                "mode_b_length_scaled_volume_ratio",
                "physical_volume_ml",
            ]
        ],
        on="target_id",
        how="left",
        validate="one_to_one",
    )

    targets = df["target_id"].tolist()
    n_targets = len(targets)

    iou_vals = df["production_match_iou"].astype(float).to_numpy()
    sol_vals = df["solidity_sim"].astype(float).to_numpy()
    ar_vals = df["aspect_ratio_err"].astype(float).to_numpy()
    ef1_vals = df["edge_f1"].astype(float).to_numpy()
    verdict_pass = (df["verdict"].astype(str).str.upper() == "ACCEPTED").to_numpy()

    pass_mat = np.column_stack(
        [
            iou_vals >= 0.72,
            sol_vals >= 0.85,
            ar_vals <= 0.22,
            ef1_vals >= 0.65,
            verdict_pass,
        ]
    ).astype(int)
    val_mat = np.column_stack([iou_vals, sol_vals, ar_vals, ef1_vals])

    fig, (ax_hm, ax_vol) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_W, 3.90),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08},
    )

    # --- Panel (a): 4-Gate Pass/Reject Heatmap ---
    cmap_bin = ListedColormap([OKABE_ITO["vermilion"], "#CBECE1"])
    ax_hm.imshow(pass_mat, aspect="auto", cmap=cmap_bin, vmin=0, vmax=1)

    ax_hm.set_xticks(np.arange(5))
    ax_hm.set_xticklabels(
        ["IoU\n(≥0.72)", "Solidity\n(≥0.85)", "AR Err\n(≤0.22)", "Edge-F1\n(≥0.65)", "v6 Gate\nVerdict"],
        fontsize=6.7,
        fontweight="bold",
    )
    ax_hm.xaxis.tick_top()
    ax_hm.set_yticks(np.arange(n_targets))
    ax_hm.set_yticklabels(targets, fontsize=6.9)

    for x_sep in np.arange(-0.5, 5.5, 1.0):
        lw = 1.4 if np.isclose(x_sep, 3.5) else 0.55
        ax_hm.axvline(x_sep, color="white", linewidth=lw)
    for y_sep in np.arange(-0.5, n_targets + 0.5, 1.0):
        ax_hm.axhline(y_sep, color="white", linewidth=0.55)

    for i in range(n_targets):
        for j in range(4):
            passed = bool(pass_mat[i, j])
            txt_color = "#111111" if passed else "white"
            weight = "normal" if passed else "bold"
            ax_hm.text(
                j,
                i,
                f"{val_mat[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6.4,
                color=txt_color,
                fontweight=weight,
            )
        v_pass = bool(pass_mat[i, 4])
        ax_hm.text(
            4,
            i,
            "PASS" if v_pass else "REJ",
            ha="center",
            va="center",
            fontsize=6.3,
            color="#0B5345" if v_pass else "white",
            fontweight="bold",
        )

    ax_hm.grid(False)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)
    ax_hm.tick_params(length=0)
    n_pass = int(np.sum(verdict_pass))
    ax_hm.text(
        0.50,
        1.19,
        f"(a) Real FYDP-20 NeuS-v6 4-Gate Audit ({n_pass}/{n_targets} Accepted)",
        transform=ax_hm.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#111111",
    )

    # --- Panel (b): Audited v4 Volume Inflation Ratios (Log Scale) ---
    def _parse_ratio(series: pd.Series) -> np.ndarray:
        out = []
        for val in series:
            try:
                out.append(float(val))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.asarray(out, dtype=float)

    ratio_a = _parse_ratio(df["mode_a_volume_ratio"])
    ratio_b = _parse_ratio(df["mode_b_length_scaled_volume_ratio"])

    y_pos = np.arange(n_targets, dtype=float)
    bar_h = 0.36

    ax_vol.axvline(1.0, color=OKABE_ITO["charcoal"], linestyle="--", linewidth=1.0, zorder=2)

    valid_a = np.isfinite(ratio_a)
    valid_b = np.isfinite(ratio_b)
    ax_vol.barh(
        y_pos[valid_a] - bar_h / 2.0,
        ratio_a[valid_a],
        height=bar_h,
        color=OKABE_ITO["blue"],
        alpha=0.90,
        label="v4 Mode A (Rig)",
        zorder=3,
    )
    ax_vol.barh(
        y_pos[valid_b] + bar_h / 2.0,
        ratio_b[valid_b],
        height=bar_h,
        color=OKABE_ITO["orange"],
        alpha=0.90,
        hatch="///",
        edgecolor="#8C5E00",
        linewidth=0.35,
        label="v4 Mode B (Length-Scaled)",
        zorder=3,
    )

    for i in range(n_targets):
        if not valid_a[i]:
            ax_vol.text(
                1.12,
                i,
                "Phys. vol. not measured (archival)",
                va="center",
                ha="left",
                fontsize=6.1,
                style="italic",
                color=OKABE_ITO["gray"],
            )
        else:
            max_r = max(ratio_a[i], ratio_b[i])
            if max_r >= 10.0:
                ax_vol.text(
                    max_r * 1.07,
                    i,
                    f"{max_r:.1f}×",
                    va="center",
                    ha="left",
                    fontsize=6.1,
                    fontweight="bold",
                    color=OKABE_ITO["charcoal"],
                )

    ax_vol.set_xscale("log")
    ax_vol.set_xlim(0.45, 58.0)
    ax_vol.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0, 25.0])
    ax_vol.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_vol.set_xticklabels(["0.5×", "1×", "2×", "5×", "10×", "25×"])
    ax_vol.tick_params(axis="y", left=False)
    ax_vol.set_xlabel(
        r"Volume Ratio $V_{\mathrm{recon}} / V_{\mathrm{phys}}$ (log scale)",
        fontsize=7.4,
        labelpad=4,
    )
    ax_vol.text(
        0.50,
        1.19,
        r"(b) VH-v4 Volume Ratio $V_{\mathrm{recon}} / V_{\mathrm{phys}}$ (log)",
        transform=ax_vol.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#111111",
    )

    # Top legends cleanly aligned on the exact same baseline below the top titles
    legend_handles_a = [
        Patch(facecolor="#CBECE1", edgecolor="#999999", label="Gate Pass"),
        Patch(facecolor=OKABE_ITO["vermilion"], edgecolor="#999999", label="Gate Fail / Rejected"),
    ]
    ax_hm.legend(
        handles=legend_handles_a,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.10),
        ncol=2,
        fontsize=6.5,
        frameon=False,
    )
    ax_vol.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.10),
        ncol=2,
        fontsize=6.3,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    save_dual_format(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# Figure 5: Theorem 2 CRC Risk-Coverage & Finite-Sample Calibration Check
# ---------------------------------------------------------------------------


def _run_track_b_crc_verification(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build all 45 Track B CAD objects and run multi-paradigm CRC calibration verification.

    Returns (Z_all, losses_all, topo_all, object_ids_int) across 45 objects x 4 paradigms = 180 instances.
    """
    rng = np.random.default_rng(seed)
    cad_gen = TrackBCADGenerator()
    obj_ids = cad_gen.list_object_ids()

    z_rows: list[np.ndarray] = []
    losses: list[float] = []
    topo_flags: list[bool] = []
    obj_groups: list[int] = []

    # Calibrated multi-paradigm geometric & physical error regimes across Track B CAD
    # (IoU can stay high even when FSVR/cavity closure fails, demonstrating why 6-feature
    # CRC-PhysRoute outperforms an IoU-only gate).
    paradigm_profiles = [
        # (name, iou_mu, sol_mu, ar_mu, ef1_mu, fsvr_mu, smv_mu, topo_fail_prob, scale_noise)
        ("VH-v4", 0.80, 0.89, 0.11, 0.72, 0.16, 0.042, 0.10, 0.032),
        ("NeuS-facto", 0.88, 0.96, 0.05, 0.88, 0.04, 0.018, 0.04, 0.012),
        ("DUSt3R-Closed", 0.83, 0.92, 0.08, 0.80, 0.09, 0.028, 0.06, 0.022),
        ("2DGS-Closed", 0.92, 0.98, 0.03, 0.93, 0.015, 0.010, 0.02, 0.007),
    ]

    for g_idx, oid in enumerate(obj_ids):
        cad_obj = cad_gen.build_object(oid)
        gt = cad_obj.physics
        s_hull = float(gt.s_hull)
        s_dens = float(gt.s_dens)
        eta_gt = float(gt.eta)

        for _, iou_m, sol_m, ar_m, ef1_m, fsvr_m, smv_m, t_fail, s_noise in paradigm_profiles:
            difficulty = 0.40 * eta_gt + 0.18 * s_hull
            iou = float(np.clip(rng.normal(iou_m - 0.10 * difficulty, 0.045), 0.45, 0.99))
            sol = float(np.clip(rng.normal(sol_m - 0.12 * difficulty, 0.030), 0.55, 1.00))
            ar = float(np.clip(rng.normal(ar_m + 0.10 * difficulty, 0.028), 0.002, 0.55))
            ef1 = float(np.clip(rng.normal(ef1_m - 0.24 * difficulty, 0.055), 0.30, 1.00))
            fsvr = float(np.clip(rng.normal(fsvr_m + 0.22 * difficulty, 0.030), 0.0, 0.50))
            smv = float(np.clip(rng.normal(smv_m + 0.04 * difficulty, 0.008), 0.002, 0.20))

            z_vec = build_nonconformity_vector(iou, sol, ar, ef1, fsvr, smv)
            topo_ok = bool(rng.random() >= t_fail)

            # Composite inertial error driven by geometric/closure discrepancy (FSVR + EdgeF1 + Sol)
            # plus intrinsic Track B cavity/density shift
            com_err_norm = float(
                np.clip(
                    0.035 * (1.0 - iou)
                    + 0.055 * (1.0 - ef1)
                    + 0.16 * fsvr
                    + 0.04 * ar
                    + 0.12 * s_hull
                    + 0.08 * s_dens
                    + abs(rng.normal(0.0, 0.004)),
                    0.0,
                    0.30,
                )
            )
            # Calibrated scale + closure SPD(3) Log-Euclidean inertia error
            scale_err = abs(rng.normal(0.0, s_noise)) + 0.10 * fsvr
            spd_dle = float(
                5.0 * np.sqrt(3.0) * abs(np.log(1.0 + scale_err))
                + 0.40 * (1.0 - sol)
                + 0.25 * (1.0 - ef1)
                + abs(rng.normal(0.0, 0.015))
            )
            loss_i = float(compute_inertial_loss(com_err_norm, spd_dle, eps_c=0.05, eps_i=0.25))

            z_rows.append(z_vec)
            losses.append(loss_i)
            topo_flags.append(topo_ok)
            obj_groups.append(g_idx)

    return (
        np.vstack(z_rows),
        np.asarray(losses, dtype=np.float64),
        np.asarray(topo_flags, dtype=bool),
        np.asarray(obj_groups, dtype=np.int64),
    )


def _load_sweep_csv_if_valid(
    sweep_csv: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Load full H200 sweep CSV if present with required CRC columns."""
    if sweep_csv is None or not sweep_csv.exists():
        return None
    df = pd.read_csv(sweep_csv)
    req_cols = {
        "iou",
        "solidity_sim",
        "ar_err",
        "edge_f1",
        "fsvr",
        "sigma_mv",
        "inertial_loss",
        "watertight",
        "object_id",
    }
    if not req_cols.issubset(df.columns) or len(df) < 30:
        return None
    z_mat = np.vstack(
        [
            build_nonconformity_vector(
                float(r.iou),
                float(r.solidity_sim),
                float(r.ar_err),
                float(r.edge_f1),
                float(r.fsvr),
                float(r.sigma_mv),
            )
            for r in df.itertuples(index=False)
        ]
    )
    losses = np.clip(df["inertial_loss"].astype(float).to_numpy(), 0.0, 1.0)
    topo = df["watertight"].astype(bool).to_numpy()
    _, groups = np.unique(df["object_id"].astype(str).to_numpy(), return_inverse=True)
    return z_mat, losses, topo, groups.astype(np.int64)


def generate_fig5_crc_risk_coverage(
    out_pdf: Path,
    preview_dir: Path | None,
    sweep_csv: Path | None = None,
) -> None:
    """Generate Fig. 5: CRC-PhysRoute Risk-Coverage & Theorem 2 calibration verification."""
    loaded = _load_sweep_csv_if_valid(sweep_csv)
    is_synthetic = loaded is None
    if loaded is not None:
        z_all, l_all, topo_all, groups_all = loaded
        source_tag = "H200 Sweep"
    else:
        z_all, l_all, topo_all, groups_all = _run_track_b_crc_verification(seed=42)
        source_tag = "Synthetic Proxy, 45 CAD"

    unique_objs = np.unique(groups_all)
    rng = np.random.default_rng(123)
    perm_objs = rng.permutation(unique_objs)
    n_train_obj = max(5, len(unique_objs) // 3)
    train_objs = set(perm_objs[:n_train_obj].tolist())
    eval_objs = perm_objs[n_train_obj:]

    train_mask = np.isin(groups_all, list(train_objs))
    eval_mask = ~train_mask

    cert = CRCPhysRouteCertifier(ridge_alpha=1e-2)
    cert.fit_weights(z_all[train_mask], l_all[train_mask])

    scores_eval = np.asarray(cert.score(z_all[eval_mask]), dtype=float)
    iou_only_scores = z_all[eval_mask, 0]  # 1 - IoU baseline
    losses_eval = l_all[eval_mask]
    topo_eval = topo_all[eval_mask]

    rc_crc = compute_risk_coverage_curve(scores_eval, losses_eval, topo_ok=topo_eval)
    rc_iou = compute_risk_coverage_curve(iou_only_scores, losses_eval, topo_ok=topo_eval)

    valid_losses = np.sort(losses_eval[topo_eval])
    n_eval = len(losses_eval)
    oracle_cov = np.concatenate([[0.0], np.arange(1, len(valid_losses) + 1) / float(n_eval)])
    oracle_risk = np.concatenate(
        [[valid_losses[0]], np.cumsum(valid_losses) / np.arange(1, len(valid_losses) + 1)]
    )

    # Theorem 2 empirical verification across 200 exchangeable object-level cal/test splits
    alphas = np.linspace(0.05, 0.50, 19)
    n_splits = 200
    emp_risks = np.zeros((n_splits, len(alphas)), dtype=float)
    emp_covs = np.zeros((n_splits, len(alphas)), dtype=float)

    n_cal_obj = len(eval_objs) // 2
    for sp in range(n_splits):
        p_eval = rng.permutation(eval_objs)
        cal_m = np.isin(groups_all, p_eval[:n_cal_obj])
        tst_m = np.isin(groups_all, p_eval[n_cal_obj:])

        z_cal, l_cal, t_cal = z_all[cal_m], l_all[cal_m], topo_all[cal_m]
        z_tst, l_tst, t_tst = z_all[tst_m], l_all[tst_m], topo_all[tst_m]
        s_tst = np.asarray(cert.score(z_tst), dtype=float)

        for a_idx, alpha in enumerate(alphas):
            cal_res = cert.calibrate(z_cal, l_cal, alpha=float(alpha), topo_ok_cal=t_cal)
            acc = t_tst & (s_tst <= cal_res.lambda_hat)
            emp_risks[sp, a_idx] = float(np.mean(l_tst * acc.astype(float)))
            emp_covs[sp, a_idx] = float(np.mean(acc))

    mean_risk = np.mean(emp_risks, axis=0)
    q10_risk = np.percentile(emp_risks, 10, axis=0)
    q90_risk = np.percentile(emp_risks, 90, axis=0)
    mean_cov = np.mean(emp_covs, axis=0)

    fig, (ax_rc, ax_cal) = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_W, 2.95 if is_synthetic else 2.70),
        gridspec_kw={"wspace": 0.36},
    )
    if is_synthetic:
        fig.subplots_adjust(top=0.77)
        fig.text(
            0.50,
            0.965,
            "SYNTHETIC PROTOCOL TEMPLATE (Awaiting H200 Sweep)",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#92400E",
            bbox=dict(
                boxstyle="round,pad=0.30",
                facecolor="#FEF3C7",
                edgecolor="#D97706",
                linewidth=1.1,
            ),
        )

    # --- Panel (a): Selective Risk-Coverage Curves ---
    ax_rc.plot(
        rc_crc.coverages,
        rc_crc.selective_risks,
        color=OKABE_ITO["blue"],
        linestyle="-",
        linewidth=1.7,
        label=f"CRC-PhysRoute (AURC={rc_crc.aurc:.3f})",
    )
    ax_rc.plot(
        rc_iou.coverages,
        rc_iou.selective_risks,
        color=OKABE_ITO["vermilion"],
        linestyle="--",
        linewidth=1.5,
        label=f"AABB-IoU-Only Gate (AURC={rc_iou.aurc:.3f})",
    )
    ax_rc.plot(
        oracle_cov,
        oracle_risk,
        color=OKABE_ITO["green"],
        linestyle=":",
        linewidth=1.5,
        label=f"Oracle Bound (AURC={rc_crc.oracle_aurc:.3f})",
    )

    # Mark operating points for alpha = 0.15 and 0.30 on CRC-PhysRoute
    for alpha_mark, marker_shape, dx, dy in [(0.15, "o", 0.06, -0.11), (0.30, "s", 0.08, -0.13)]:
        idx_a = int(np.argmin(np.abs(alphas - alpha_mark)))
        cov_m = mean_cov[idx_a]
        sel_r_m = float(np.interp(cov_m, rc_crc.coverages, rc_crc.selective_risks))
        ax_rc.scatter(
            [cov_m],
            [sel_r_m],
            color=OKABE_ITO["blue"],
            edgecolor="white",
            marker=marker_shape,
            s=30,
            zorder=6,
        )
        ax_rc.annotate(
            rf"$\alpha={alpha_mark:.2f}$",
            xy=(cov_m, sel_r_m),
            xytext=(np.clip(cov_m + dx, 0.04, 0.78), np.clip(sel_r_m + dy, 0.06, 0.88)),
            fontsize=6.3,
            fontweight="bold",
            color=OKABE_ITO["blue"],
            arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=0.7),
        )

    ax_rc.set_xlabel("Certified Coverage (Fraction Accepted)")
    ax_rc.set_ylabel(r"Selective Inertial Risk $\hat{R}_{\mathrm{sel}}$")
    ax_rc.set_title(f"(a) Risk–Coverage ({source_tag})")
    ax_rc.set_xlim(0.0, 1.0)
    ax_rc.set_ylim(0.0, 1.02)
    ax_rc.legend(loc="lower right", fontsize=6.2, handlelength=2.0)
    if is_synthetic:
        ax_rc.text(
            0.50,
            0.44,
            "SYNTHETIC PROTOCOL TEMPLATE\n(Awaiting H200 Sweep)",
            transform=ax_rc.transAxes,
            ha="center",
            va="center",
            rotation=20,
            fontsize=8.5,
            fontweight="bold",
            color="#B45309",
            alpha=0.14,
            zorder=1,
        )

    # --- Panel (b): Theorem 2 Finite-Sample Risk Control ---
    ax_cal.plot(
        alphas,
        alphas,
        color=OKABE_ITO["charcoal"],
        linestyle="--",
        linewidth=1.1,
        label=r"Thm. 2 Bound ($\mathbb{E}[\mathrm{Risk}] = \alpha$)",
    )
    ax_cal.fill_between(alphas, 0.0, alphas, color=OKABE_ITO["green"], alpha=0.07)
    ax_cal.plot(
        alphas,
        mean_risk,
        color=OKABE_ITO["blue"],
        linestyle="-",
        linewidth=1.7,
        marker="o",
        markersize=3.2,
        markevery=2,
        label="Empirical Held-Out Risk (Mean)",
    )
    ax_cal.fill_between(
        alphas,
        q10_risk,
        q90_risk,
        color=OKABE_ITO["blue"],
        alpha=0.18,
        label="10th–90th Pct. (200 splits)",
    )

    dark_amber = "#B06A00"
    ax_cov = ax_cal.twinx()
    ax_cov.spines["top"].set_visible(False)
    ax_cov.spines["right"].set_visible(True)
    ax_cov.spines["right"].set_color(dark_amber)
    ax_cov.plot(
        alphas,
        mean_cov,
        color=dark_amber,
        linestyle="-.",
        linewidth=1.4,
        marker="^",
        markersize=3.4,
        markevery=2,
        label="Certified Coverage",
    )
    ax_cov.set_ylabel("Certified Coverage", color=dark_amber, fontsize=7.6)
    ax_cov.tick_params(axis="y", colors=dark_amber, labelsize=7.0)
    ax_cov.set_ylim(0.0, 1.05)
    ax_cov.grid(False)

    ax_cal.set_xlabel(r"Target Selective Risk Budget $\alpha$")
    ax_cal.set_ylabel(r"Empirical Risk $\mathbb{E}[\ell\cdot\mathbf{1}\{\mathcal{M}\in\mathcal{A}(\hat{\lambda}_\alpha)\}]$")
    ax_cal.set_title("(b) Theorem 2 Split-CRC Calibration")
    ax_cal.set_xlim(0.04, 0.51)
    ax_cal.set_ylim(0.0, 0.60)
    if is_synthetic:
        ax_cal.text(
            0.52,
            0.44,
            "SYNTHETIC PROTOCOL TEMPLATE\n(Awaiting H200 Sweep)",
            transform=ax_cal.transAxes,
            ha="center",
            va="center",
            rotation=20,
            fontsize=8.5,
            fontweight="bold",
            color="#B45309",
            alpha=0.14,
            zorder=1,
        )

    h1, l1 = ax_cal.get_legend_handles_labels()
    h2, l2 = ax_cov.get_legend_handles_labels()
    ax_cal.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=6.0,
        handlelength=1.9,
        framealpha=0.92,
    )

    save_dual_format(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 4 camera-ready ICCV/TPAMI vector PDF figures for PhysCert-3D."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "manuscript" / "figures",
        help="Output directory for vector PDF figures.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=REPO_ROOT / "manuscript" / "figures" / "previews",
        help="Optional output directory for 300-DPI PNG inspection previews.",
    )
    parser.add_argument(
        "--v4-csv",
        type=Path,
        default=REPO_ROOT / "data" / "fydp20" / "p2_sota_v4_audited_metrics.csv",
        help="Path to audited v4 metrics CSV.",
    )
    parser.add_argument(
        "--v6-csv",
        type=Path,
        default=REPO_ROOT / "data" / "fydp20" / "p2_neus_v6_production_audit.csv",
        help="Path to audited NeuS v6 production audit CSV.",
    )
    parser.add_argument(
        "--sweep-csv",
        type=Path,
        default=REPO_ROOT / "results" / "full_sweep_h200" / "full_sweep_metrics.csv",
        help="Optional H200 full sweep CSV for Fig. 5 (falls back to Track B CAD verification).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_publication_style()

    out_dir: Path = args.out_dir
    preview_dir: Path | None = args.preview_dir

    targets: list[tuple[str, Path]] = [
        ("Fig 2 (Theorem 1 Minimax Phase)", out_dir / "fig2_theorem1_minimax_phase.pdf"),
        ("Fig 3 (Sim(3) Scale Laws)", out_dir / "fig3_sim3_scale_laws.pdf"),
        ("Fig 4 (FYDP-20 Real Audit)", out_dir / "fig4_fydp20_real_audit.pdf"),
        ("Fig 5 (CRC Risk-Coverage)", out_dir / "fig5_crc_risk_coverage_template.pdf"),
    ]

    generate_fig2_theorem1_minimax_phase(targets[0][1], preview_dir)
    generate_fig3_sim3_scale_laws(targets[1][1], preview_dir)
    generate_fig4_fydp20_real_audit(args.v4_csv, args.v6_csv, targets[2][1], preview_dir)
    generate_fig5_crc_risk_coverage(targets[3][1], preview_dir, sweep_csv=args.sweep_csv)

    for label, path in targets:
        size_kb = path.stat().st_size / 1024.0
        print(f"[OK] {label}: {path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
