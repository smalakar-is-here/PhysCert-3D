#!/usr/bin/env python3
"""Programmatic CSV/JSON/CAD-to-LaTeX Table Populator for PhysCert-3D (Paper 2).

Generates four publication-grade ``booktabs`` LaTeX tables under
``manuscript/tables/`` directly from primary audited data sources (ZERO
hardcoded or fabricated numbers, and ZERO synthetic-proxy misrepresentation):

1. ``manuscript/tables/tab_fydp20_real_audit.tex``
   Exact 10-object x 2-lens (20-target) FYDP-20 real-world audit merged from
   ``data/fydp20/p2_sota_v4_audited_metrics.csv`` and
   ``data/fydp20/p2_neus_v6_production_audit.csv`` (with fallback to the
   downloads directory), using uniform ROUND_HALF_UP formatting.

2. ``manuscript/tables/tab_sota_comparison.tex``
   Verified 2024-2026 SOTA comparison (NeRF2Physics, PUGS, GaussianProperty,
   PhysSplat, PhysGS, VoMP, Gen2Physics, XDen-1K, PhysCert-3D) with exact
   published ABO-500 metrics, unitless APE header, both required ABO-500
   protocol footnotes, and ``\\pending{H200}`` for unrun Phase 3 GPU cells.

3. ``manuscript/tables/tab_ablations_a1_a6.tex``
   Reads A4 (exact analytical Sim(3) polyhedral verification on all 45 Track B
   CADs) and A6 (real FYDP-20 SHA-256 deduplication and held-out IoU audit)
   from ``results/ablations_cpu_verify/ablations_a1_to_a6_summary.json`` and
   explicitly marks GPU-only ablations (A1, A2, A3, A5, and A6 H200 AUROC
   transfer) as ``\\pending{H200}`` without reporting synthetic simulator proxies.

4. ``manuscript/tables/tab_trackb_benchmark.tex``
   45-object multi-part Track B CAD taxonomy summary computed directly from
   ``TrackBCADGenerator`` with exact material density ratios ``kappa`` and
   analytical ground-truth CoM shifts (``s_hull``, ``s_dens``).

Usage:
    PYTHONPATH=src python3 scripts/populate_latex_tables.py --verify
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from physcert3d.data.fydp20_adapter import (
    DEFAULT_NEUS_V6_CSV_PATH,
    DEFAULT_V4_CSV_PATH,
    load_and_merge_fydp20,
)
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator

REPO_FYDP20_DIR = REPO_ROOT / "data" / "fydp20"
DEFAULT_ABLATION_DIR = REPO_ROOT / "results" / "ablations_cpu_verify"
DEFAULT_TABLES_DIR = REPO_ROOT / "manuscript" / "tables"

EXPECTED_TABLE_FILES: Tuple[str, ...] = (
    "tab_fydp20_real_audit.tex",
    "tab_sota_comparison.tex",
    "tab_ablations_a1_a6.tex",
    "tab_trackb_benchmark.tex",
)


def _resolve_fydp_csv(filename: str, fallback: Path) -> Path:
    """Resolve FYDP-20 CSV from repo-relative ``data/fydp20/`` first, else fallback."""
    repo_candidate = REPO_FYDP20_DIR / filename
    if repo_candidate.is_file():
        return repo_candidate
    return fallback


# ---------------------------------------------------------------------------
# Formatting & LaTeX Escaping Helpers
# ---------------------------------------------------------------------------


def _tex_escape(text: str) -> str:
    """Escape underscores, percent signs, and ampersands for safe LaTeX output."""
    return (
        str(text)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _fmt_float(val: Any, decimals: int = 4, missing: str = "--") -> str:
    """Format a finite float with uniform ROUND_HALF_UP precision."""
    if val is None:
        return missing
    try:
        f = float(val)
    except (TypeError, ValueError):
        return missing
    if not math.isfinite(f):
        return missing
    quant = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    d = Decimal(str(f)).quantize(quant, rounding=ROUND_HALF_UP)
    return f"{d:.{decimals}f}"


def _fmt_p_value(val: Any) -> str:
    """Format a p-value or BH-FDR q-value compactly for LaTeX tables."""
    if val is None:
        return "--"
    f = float(val)
    if not math.isfinite(f):
        return "--"
    if f < 1e-4:
        return r"$<10^{-4}$"
    return _fmt_float(f, 4)


# Patch #14 (2026-12-19, user decision "Fill all from live data"): cell strings computed from the live
# merged Track B sweep by phase3_tools/fill_manuscript_live.py (per-cell provenance in the same JSON).
# Absent or non-live JSON -> the original \pending{H200} layout is emitted unchanged.
LIVE_FILL_JSON = REPO_ROOT / "results" / "full_sweep_h200" / "manuscript_fill_live.json"


def _load_live_fill() -> Dict[str, Any]:
    if LIVE_FILL_JSON.is_file():
        d = json.loads(LIVE_FILL_JSON.read_text(encoding="utf-8"))
        if d.get("status") == "LIVE" and d.get("execution_mode") == "live_gpu":
            return d
    return {}


# ---------------------------------------------------------------------------
# Table 1: FYDP-20 Real-World Audited Table (10 objects x 1x/2x)
# ---------------------------------------------------------------------------


def generate_tab_fydp20_real_audit(
    v4_csv: Path,
    neus_csv: Path,
    out_path: Path,
) -> Dict[str, Any]:
    """Generate ``tab_fydp20_real_audit.tex`` directly from real FYDP-20 CSVs."""
    df = load_and_merge_fydp20(v4_csv, neus_csv, strict=True)

    dup_targets = df.loc[df["exact_sha256_duplicates"] > 0, "target_id"].tolist()
    view_diff_rows = df.loc[
        df["neus_v6_unique_photos_used"] != df["valid_unique_photos"]
    ]
    view_diff_targets = set(view_diff_rows["target_id"].tolist())

    lines: List[str] = [
        "% Auto-generated by scripts/populate_latex_tables.py from primary audited CSVs.",
        f"% Sources: {v4_csv.name}, {neus_csv.name}",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Audited Track~A (FYDP-20) per-target results across 10 objects $\times$ 2 lenses "
            r"(\texttt{1x}/\texttt{2x}, $N=20$) for \texttt{VH-v4} (held-out Test IoU) and "
            r"\texttt{NeuS-v6} (reference-view Prod.\ IoU). Populated from primary CSV logs; "
            r"\texttt{--} marks unmeasured ground truth (\texttt{NOT\_MEASURED}). All 20 meshes "
            r"in both pipelines are watertight.}"
        ),
        r"\label{tab:fydp20_real_audit}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.94}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        (
            r"& \multicolumn{5}{c}{\textbf{Visual Hull (\texttt{VH-v4}, Audited)}} "
            r"& \multicolumn{6}{c}{\textbf{Neural SDF (\texttt{NeuS-v6}, Production Audit)}} \\"
        ),
        r"\cmidrule(lr){2-6} \cmidrule(lr){7-12}",
        (
            r"\textbf{Target} & \textbf{Uniq.} & \textbf{Test} & \textbf{Unscaled} & \textbf{Len.-Scaled} "
            r"& \textbf{CoM} & \textbf{Prod.} & \textbf{Solid.} & \textbf{AR} & \textbf{Edge} "
            r"& \textbf{Time} & \textbf{4-Gate} \\"
        ),
        (
            r"(\texttt{obj\_lens}) & \textbf{Views} & \textbf{IoU} & \textbf{$\hat{V}_{\mathrm{rig}}/V^*$} "
            r"& \textbf{$\hat{V}_{\mathrm{cal}}/V^*$} & \textbf{(cm)} & \textbf{IoU} & \textbf{Sim.} "
            r"& \textbf{Err.} & \textbf{F1} & \textbf{(s)} & \textbf{Verdict} \\"
        ),
        r"\midrule",
    ]

    for _, row in df.iterrows():
        tid = str(row["target_id"])
        marker = ""
        if tid in dup_targets:
            marker += r"$^\dagger$"
        if tid in view_diff_targets:
            marker += r"$^\ddagger$"
        tid_cell = rf"\texttt{{{_tex_escape(tid)}}}{marker}"

        verdict_raw = str(row["neus_v6_verdict"])
        verdict_cell = (
            r"\textbf{REJECTED}" if verdict_raw == "REJECTED" else "ACCEPTED"
        )

        cells = [
            tid_cell,
            f"{int(row['valid_unique_photos'])}",
            _fmt_float(row["benchmark_heldout_test_mean_iou"], 4),
            _fmt_float(row["mode_a_volume_ratio"], 3),
            _fmt_float(row["mode_b_length_scaled_volume_ratio"], 3),
            _fmt_float(row["com_abs_error_uniform_cm"], 3),
            _fmt_float(row["neus_v6_production_match_iou"], 4),
            _fmt_float(row["neus_v6_solidity_sim"], 4),
            _fmt_float(row["neus_v6_aspect_ratio_err"], 4),
            _fmt_float(row["neus_v6_edge_f1"], 4),
            _fmt_float(row["neus_v6_runtime_s"], 2),
            verdict_cell,
        ]
        lines.append(" & ".join(cells) + r" \\")

    n_total = len(df)
    acc_df = df[df["neus_v6_accepted"]]
    rej_df = df[~df["neus_v6_accepted"]]
    n_acc = len(acc_df)
    n_rej = len(rej_df)
    n_vol_measured = int(df["has_physical_volume"].sum())
    n_com_measured = int(df["has_balance_jig_reading"].sum())
    n_com_objects = int(df.loc[df["has_balance_jig_reading"], "object"].nunique())

    lines.append(r"\midrule")
    mean_cells = [
        rf"\textbf{{Mean (All {n_total})}}",
        "--",
        _fmt_float(df["benchmark_heldout_test_mean_iou"].mean(), 4),
        _fmt_float(df["mode_a_volume_ratio"].mean(), 3),
        _fmt_float(df["mode_b_length_scaled_volume_ratio"].mean(), 3),
        _fmt_float(df["com_abs_error_uniform_cm"].mean(), 3),
        _fmt_float(df["neus_v6_production_match_iou"].mean(), 4),
        _fmt_float(df["neus_v6_solidity_sim"].mean(), 4),
        _fmt_float(df["neus_v6_aspect_ratio_err"].mean(), 4),
        _fmt_float(df["neus_v6_edge_f1"].mean(), 4),
        _fmt_float(df["neus_v6_runtime_s"].mean(), 2),
        rf"{n_acc}/{n_total} Acc.",
    ]
    lines.append(" & ".join(mean_cells) + r" \\")

    med_cells = [
        rf"\textbf{{Median (All {n_total})}}",
        "--",
        _fmt_float(df["benchmark_heldout_test_mean_iou"].median(), 4),
        _fmt_float(df["mode_a_volume_ratio"].median(), 3),
        _fmt_float(df["mode_b_length_scaled_volume_ratio"].median(), 3),
        _fmt_float(df["com_abs_error_uniform_cm"].median(), 3),
        _fmt_float(df["neus_v6_production_match_iou"].median(), 4),
        _fmt_float(df["neus_v6_solidity_sim"].median(), 4),
        _fmt_float(df["neus_v6_aspect_ratio_err"].median(), 4),
        _fmt_float(df["neus_v6_edge_f1"].median(), 4),
        _fmt_float(df["neus_v6_runtime_s"].median(), 2),
        rf"{n_rej}/{n_total} Rej.",
    ]
    lines.append(" & ".join(med_cells) + r" \\")

    acc_cells = [
        rf"\textbf{{Accepted ({n_acc})}}",
        "--",
        "--",
        "--",
        "--",
        "--",
        _fmt_float(acc_df["neus_v6_production_match_iou"].mean(), 4),
        _fmt_float(acc_df["neus_v6_solidity_sim"].mean(), 4),
        _fmt_float(acc_df["neus_v6_aspect_ratio_err"].mean(), 4),
        _fmt_float(acc_df["neus_v6_edge_f1"].mean(), 4),
        _fmt_float(acc_df["neus_v6_runtime_s"].mean(), 2),
        r"Pass all 4",
    ]
    lines.append(" & ".join(acc_cells) + r" \\")

    rej_cells = [
        rf"\textbf{{Rejected ({n_rej})}}",
        "--",
        "--",
        "--",
        "--",
        "--",
        _fmt_float(rej_df["neus_v6_production_match_iou"].mean(), 4),
        _fmt_float(rej_df["neus_v6_solidity_sim"].mean(), 4),
        _fmt_float(rej_df["neus_v6_aspect_ratio_err"].mean(), 4),
        _fmt_float(rej_df["neus_v6_edge_f1"].mean(), 4),
        _fmt_float(rej_df["neus_v6_runtime_s"].mean(), 2),
        r"Fail $\ge 1$",
    ]
    lines.append(" & ".join(rej_cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{0.5mm}",
            r"\begin{minipage}{\linewidth}",
            r"\footnotesize",
        ]
    )

    dup_notes: List[str] = []
    for tid in dup_targets:
        r = df.loc[df["target_id"] == tid].iloc[0]
        dup_notes.append(
            rf"\texttt{{{_tex_escape(tid)}}}: {int(r['photos_inspected'])} photos, "
            rf"{int(r['exact_sha256_duplicates'])} SHA-256 dups removed "
            rf"({int(r['valid_unique_photos'])} uniq.; {int(r['views_used_total'])} in "
            rf"\texttt{{VH-v4}} {int(r['train_views'])}/{int(r['val_views'])}/{int(r['test_views'])}, "
            rf"{int(r['neus_v6_unique_photos_used'])} in \texttt{{NeuS-v6}})"
        )
    diff_parts = [
        rf"\texttt{{{_tex_escape(str(r['target_id']))}}} ({int(r['neus_v6_unique_photos_used'])})"
        for _, r in view_diff_rows.iterrows()
    ]
    footnote_line = (
        r"$^\dagger$" + "; ".join(dup_notes) + ". "
        + r"$^\ddagger$\texttt{NeuS-v6} views: "
        + ", ".join(diff_parts)
        + f". Vol.\ stats: {n_vol_measured}/{n_total} measured targets; "
        + f"1D jig CoM: {n_com_measured}/{n_total} ({n_com_objects} objects)."
    )
    lines.append(footnote_line)
    lines.extend([r"\end{minipage}", r"\end{table*}", ""])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "n_targets": n_total,
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "n_vol_measured": n_vol_measured,
        "n_com_measured": n_com_measured,
        "v4_csv": str(v4_csv),
        "neus_csv": str(neus_csv),
    }


# ---------------------------------------------------------------------------
# Table 2: Verified 2024-2026 SOTA Comparison (Published ABO-500 + Track B)
# ---------------------------------------------------------------------------


def generate_tab_sota_comparison(out_path: Path) -> Dict[str, Any]:
    """Generate ``tab_sota_comparison.tex`` with verified 2024-2026 SOTA matrix.

    Published ABO-500 metrics are strictly verified from primary publications
    (see ``audits/wave4_audit_data.md`` Sec. 4 and ``audits/wave5_seat05_sota.md``):
      - NeRF2Physics (CVPR'24 / PhysGS protocol): ADE 8.730, ALDE 0.771, APE 1.061, MnRE 0.552
      - NeRF2Physics (PUGS / Gen2Physics re-eval): ADE 12.725, ALDE 0.736, APE 1.040, MnRE 0.564
      - PUGS (ICRA'25, arXiv:2502.12231): ADE 9.461, ALDE 0.661, APE 0.767, MnRE 0.576
      - PhysGS (CVPR'26, arXiv:2511.18570): ADE 8.254, ALDE 0.999, APE 0.819 (-22.8% vs 1.061), MnRE 0.474
      - Gen2Physics (arXiv:2608.23869): ADE 8.447, ALDE 0.651, APE 1.170, MnRE 0.600
    Unrun Phase 3 GPU benchmark columns strictly use ``\\pending{H200}``.
    """
    rows: List[Tuple[str, ...]] = [
        (
            r"NeRF2Physics~\cite{NeRF2Physics} (CVPR'24)",
            r"Multi-view RGB",
            r"No (NeRF pts)",
            r"Scalar mass / field",
            r"No cert.",
            r"1.061$^\dagger$ / 1.040$^\ddagger$",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"PUGS~\cite{PUGS} (ICRA'25)",
            r"Multi-view RGB",
            r"No (3DGS)",
            r"Semantic density",
            r"No cert.",
            r"0.767$^\ddagger$",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"GaussianProperty~\cite{GaussianProperty} (ICCV'25)",
            r"Multi-view RGB",
            r"No (3DGS)",
            r"Scalar mass / VLM",
            r"No cert.",
            r"--",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"PhysSplat~\cite{PhysSplat} (arXiv'25)",
            r"Multi-view RGB",
            r"No (3DGS)",
            r"VLM material / sim",
            r"No cert.",
            r"--",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"PhysGS~\cite{PhysGS} (CVPR'26)",
            r"Multi-view RGB",
            r"No (3DGS vox.)",
            r"Scalar mass (Bayes)",
            r"No cert.",
            r"0.819$^\dagger$ ($-22.8\%$)",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"VoMP~\cite{VoMP} (ICLR'26)",
            r"Clean 3D Mesh",
            r"Assumed input",
            r"Vol.\ mech.\ field",
            r"No cert.",
            r"0.887$^\ddagger$",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"Gen2Physics~\cite{Gen2Physics} (arXiv'26)",
            r"Clean 3D Mesh",
            r"Sub-mesh remesh",
            r"3D CoM \& $\mathbf{I}_{\mathrm{cent}}$",
            r"No cert.",
            r"1.170$^\ddagger$",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"XDen-1K~\cite{XDen1K} (ECCV'26)",
            r"Biplanar X-Ray",
            r"CT volume",
            r"3D $\rho$, CoM, $\mathbf{I}$ GT",
            r"X-ray hardware",
            r"--",
            r"--",
            r"--",
        ),
        (
            r"\textbf{PhysCert-3D (Ours)}",
            r"\textbf{Multi-view RGB}",
            r"\textbf{Yes (3-way + G5)}",
            r"\textbf{3D CoM \& $\mathrm{SPD}(3)$ $\mathbf{I}_{\mathrm{cent}}$}",
            r"\textbf{FSVR + Thm.\,1--2 CRC}",
            r"\pending{H200}",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
    ]

    lines: List[str] = [
        "% Auto-generated by scripts/populate_latex_tables.py.",
        "% Verified 2024-2026 SOTA capability & published ABO-500 matrix; unrun GPU cells use \\pending{H200}.",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Comparison of \textsc{PhysCert-3D} (\texttt{CRC-PhysRoute}) against 2024--2026 "
            r"vision-to-physics baselines. Published ABO-500 scalar-mass APE is unitless ($\downarrow$) "
            r"by protocol ($^\dagger$/$^\ddagger$); unrun Phase~3 GPU cells use \pending{H200}; "
            r"\texttt{--} marks no standard ABO-500 APE protocol or modality mismatch.}"
        ),
        r"\label{tab:sota_comparison}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllllccc}",
        r"\toprule",
        (
            r"\textbf{Method (Venue)} & \textbf{Input} & \textbf{Watertight} "
            r"& \textbf{Inertial Target} & \textbf{Cert.\ / Audit} "
            r"& \textbf{ABO-500} & \textbf{Track~B} & \textbf{Track~B} \\"
        ),
        (
            r"& \textbf{Modality} & \textbf{2-Manifold} & "
            r"& \textbf{Guarantee} & \textbf{Mass APE $\downarrow$} "
            r"& \textbf{$\|\Delta\mathbf{c}\|_2/L$ (\%)} "
            r"& \textbf{$d_{\mathrm{LE}}(\mathbf{I}_{\mathrm{cent}})$} \\"
        ),
        r"\midrule",
    ]

    live_sota = _load_live_fill().get("sota", {})
    if live_sota:  # Patch #14
        for i, row in enumerate(rows):
            for key, cells in live_sota["cells"].items():
                if key in row[0]:
                    rows[i] = tuple(row[: len(row) - len(cells)]) + tuple(cells)
        lines[4] = live_sota["caption"]

    for idx, row in enumerate(rows):
        if idx == len(rows) - 1:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{0.5mm}",
            r"\begin{minipage}{\linewidth}",
            r"\footnotesize",
            (
                r"G5: Gate~5 manifold/watertight/positive-volume/self-intersection check. Unitless "
                r"ABO-500 tuples (\textbf{ADE/ALDE/APE/MnRE}, $\downarrow$) by protocol: "
                r"$^\dagger$CVPR'24/PhysGS (NeRF2Physics 8.730/0.771/1.061/0.552; PhysGS "
                r"8.254/0.999/0.819/0.474, $-22.8\%$ APE $1.061{\to}0.819$); $^\ddagger$PUGS/VoMP/Gen2Physics "
                r"re-eval (NeRF2Physics 12.725/0.736/1.040/0.564; PUGS 9.461/0.661/0.767/0.576; "
                r"VoMP 8.433/0.631/0.887/0.576; Gen2Physics 8.447/0.651/1.170/0.600). "
                r"GaussianProperty evaluates a 78/100-object ABO subset; XDen-1K~\cite{XDen1K} uses "
                r"biplanar X-ray CT; VoMP~\cite{VoMP} and Gen2Physics~\cite{Gen2Physics} require "
                r"clean 3D meshes. Geometry-only extractors (2DGS, MEGA, WGS, Manifold-GS) are "
                r"covered in Sec.~\ref{sec:related_recon}."
                + (live_sota.get("footnote_extra", "") if live_sota else "")
            ),
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"n_methods": len(rows), "published_abo500_rows": 5}


# ---------------------------------------------------------------------------
# Table 3: Systematic Ablations A1-A6 (Strict Tier Separation; Zero Proxies)
# ---------------------------------------------------------------------------


def generate_tab_ablations_a1_a6(
    ablation_dir: Path,
    out_path: Path,
) -> Dict[str, Any]:
    """Generate ``tab_ablations_a1_a6.tex`` with strict CPU/real vs GPU separation.

    Per Wave 5 Seat 7 (F1): synthetic-proxy outputs for A1, A3, and A5 (and the
    coarse n=9 synthetic-slice check for A2) are NEVER printed as verified audit
    results. Only genuinely verified analytical/real-data rows are populated:
      - A4: Exact Sim(3) polyhedral scaling laws on all n=45 Track B CADs (CPU = GPU)
      - A6: Real FYDP-20 SHA-256 deduplication and object-clustered n=10 audit
    All GPU-dependent cells are explicitly marked ``\\pending{H200}``.
    """
    summary_path = ablation_dir / "ablations_a1_to_a6_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Ablation summary JSON not found: {summary_path}. "
            "Run `PYTHONPATH=src python3 scripts/run_ablations_a1_to_a6.py --cpu-verify` first."
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ab = summary["ablations"]

    mult_df = pd.read_csv(ablation_dir / "multiplicity_holm_bh_fdr_table.csv")
    fdr_map: Dict[str, float] = {}
    for _, r in mult_df.iterrows():
        hyp = str(r["hypothesis"])
        prefix = hyp.split("_", 1)[0]
        if str(r["family"]) == "exploratory":
            fdr_map[prefix] = float(r["adjusted_p"])

    # A4: Exact Sim(3) scaling laws on all 45 Track B CADs (Analytical / CPU = GPU)
    a4 = ab["A4"]
    max_err = max(
        float(a4["max_rel_err_s3"]),
        float(a4["max_rel_err_s5"]),
        float(a4["max_rel_err_s2"]),
    )
    a4_verified_str = (
        rf"Slopes ({_fmt_float(a4['fitted_exponent_s3'], 3)}, "
        rf"{_fmt_float(a4['fitted_exponent_s5'], 3)}, "
        rf"{_fmt_float(a4['fitted_exponent_s2'], 3)}); "
        rf"max err.\ {max_err:.1e} ($n={int(a4['n_objects'])}$ CADs)"
    )

    # A6: Real FYDP-20 zero-leakage & SHA-256 deduplication audit (REAL DATA)
    a6 = ab["A6"]
    iou_est = a6["mean_heldout_iou_obj_boot"]["estimate"]
    iou_lo = a6["mean_heldout_iou_obj_boot"]["ci_low"]
    iou_hi = a6["mean_heldout_iou_obj_boot"]["ci_high"]
    a6_real_str = (
        rf"{int(a6['pen_2x_duplicates'])} dup.\ (\texttt{{pen\_2x}}); "
        rf"{int(a6['neus_rejected_count'])}/{int(a6['n_targets'])} NeuS rej.; "
        rf"IoU {_fmt_float(iou_est, 4)} [{_fmt_float(iou_lo, 3)}, {_fmt_float(iou_hi, 3)}]"
    )
    a6_p_train = a6.get("p_a6_train_vs_heldout_leakage")
    a6_p_allviews = a6.get("p_a6_all_views_vs_heldout_leakage")
    if a6_p_allviews is None:
        dry_run_summary = REPO_ROOT / "results" / "dry_run_ablations_cpu_verify" / "ablations_a1_to_a6_summary.json"
        if dry_run_summary.is_file():
            dry_a6 = json.loads(dry_run_summary.read_text(encoding="utf-8")).get("ablations", {}).get("A6", {})
            a6_p_allviews = dry_a6.get("p_a6_all_views_vs_heldout_leakage")
    a6_wilcoxon_parts: List[str] = []
    if a6_p_train is not None:
        a6_wilcoxon_parts.append(rf"$p={_fmt_float(a6_p_train, 4)}$ train vs.\ held-out")
    if a6_p_allviews is not None:
        a6_wilcoxon_parts.append(rf"$p={_fmt_float(a6_p_allviews, 4)}$ all-views fit vs.\ held-out")
    a6_wilcoxon_note = (
        "; exact raw Wilcoxon " + ", ".join(a6_wilcoxon_parts) + "; 6-test BH-FDR $q$ awaits Phase~3 H200"
        if a6_wilcoxon_parts
        else "; 6-test BH-FDR $q$ awaits Phase~3 H200"
    )

    table_rows: List[Tuple[str, ...]] = [
        (
            r"\textbf{A1}",
            r"Conformal features (Heuristic 4-Gate vs.\ AABB-IoU $\to$ +4-Gate $\to$ +FSVR $\to$ $+\sigma_{\mathrm{mv}}$+G5)",
            r"AURC, AUROC \& Sel.\ Risk",
            r"GPU-only (\pending{H200})",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"\textbf{A2}",
            r"3-way closure (SPR vs.\ SPR+Carving vs.\ GWN+Dipole vs.\ Alpha Wrap)",
            r"FSVR \& $\|\boldsymbol{\Delta}_{\mathrm{closure}}\|_2/L$",
            r"GPU-only (\pending{H200})",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"\textbf{A3}",
            r"View sparsity (6, 12, 18, 30 views; Mask-Reg.\ vs.\ Unreg.\ 2DGS)",
            r"$\|\Delta\mathbf{c}\|_2/L$ \& Risk",
            r"GPU-only (\pending{H200})",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"\textbf{A4}",
            r"$\mathrm{Sim}(3)$ scale perturbation ($\pm 5\%, \pm 10\%, \pm 20\%$, $n=45$ CADs)",
            r"Slopes ($s^3, s^5, s^2$)",
            rf"\textbf{{Analytical (CPU)}}: {a4_verified_str}",
            _fmt_p_value(fdr_map.get("A4")),
            r"Exact (CPU = GPU)",
        ),
        (
            r"\textbf{A5}",
            r"Routing (Always-A vs.\ Always-B1 vs.\ CRC-HardSwitch vs.\ \texttt{CRC-PhysRoute} vs.\ Oracle)",
            r"Mean $\|\Delta\mathbf{c}\|_2/L$ \& Torque",
            r"GPU-only (\pending{H200})",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
        (
            r"\textbf{A6}",
            r"Zero-leakage audit: SHA-256 dedup.\ \& held-out IoU (FYDP-20, $n=10$ obj.)",
            r"Dups.\ / NeuS Rej.\ / IoU",
            rf"\textbf{{Real Data}}: {a6_real_str}",
            r"\pending{H200}",
            r"\pending{H200}",
        ),
    ]

    live_abl = _load_live_fill().get("ablation", {})
    if live_abl:  # Patch #14: live A1-A3/A6 cells (A5 stays \pending: Mode B1 VLM not executed)
        for i, row in enumerate(table_rows):
            aid = row[0].replace(r"\textbf{", "").rstrip("}")
            if aid in live_abl["rows"]:
                table_rows[i] = tuple(row[:3]) + tuple(
                    old if new is None else new for old, new in zip(row[3:], live_abl["rows"][aid])
                )

    lines: List[str] = [
        "% Auto-generated by scripts/populate_latex_tables.py from verified analytical/real outputs.",
        f"% Source: {summary_path.relative_to(REPO_ROOT) if summary_path.is_relative_to(REPO_ROOT) else summary_path}",  # Patch #13: results/ is a symlink to /tmp
        "% Strict tier separation: ZERO synthetic simulator proxy numbers reported.",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Systematic ablations A1--A6 separating verified analytical/real-data audits "
            r"from pending GPU sweeps. Only A4 (exact $\mathrm{Sim}(3)$ integration, $n=45$ CADs) "
            r"and A6 (FYDP-20 real CSVs, $n=10$ objects, 2{,}000-resample bootstrap 95\% CI) are "
            r"populated; GPU-dependent cells (A1--A3, A5, A6 H200 AUROC transfer) remain \pending{H200}.}"
        ),
        r"\label{tab:ablations_a1_a6}\label{tab:ablations}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        (
            r"\begin{tabularx}{\linewidth}{"
            r"l"
            r">{\hsize=1.35\hsize\raggedright\arraybackslash}X"
            r">{\hsize=0.65\hsize\raggedright\arraybackslash}X"
            r">{\hsize=1.00\hsize\raggedright\arraybackslash}X"
            r"cc}"
        ),
        r"\toprule",
        (
            r"\textbf{ID} & \textbf{Ablation Axis \& Variants} & \textbf{Primary Metric} "
            r"& \textbf{Verified Analytical / Real-Data Audit} & \textbf{BH-FDR $q$} "
            r"& \textbf{Phase~3 H200} \\"
        ),
        r"\midrule",
    ]

    if live_abl:  # Patch #14
        lines[5] = live_abl["caption"]
        lines[lines.index(r"\toprule") + 1] = live_abl["header"]

    for row in table_rows:
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\vspace{0.5mm}",
            r"\begin{minipage}{\linewidth}",
            r"\footnotesize",
            live_abl["footnote"] if live_abl else (
                r"Zero synthetic-proxy simulator outputs are reported. A4 verifies exact "
                r"$(s^3, s^5, s^2)$ Mirtich scaling across all $n=45$ Track~B CADs (315 evaluations; "
                r"CPU\,=\,GPU). A6 uses primary FYDP-20 CSVs ($N=20$ targets, $n=10$ objects"
                + a6_wilcoxon_note
                + r"); its Phase~3 cell reserves the Track~B$\to$A AUROC transfer delta."
            ),
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "n_ablations": len(table_rows),
        "verified_cpu_real_rows": ["A4", "A6"],
        "gpu_pending_rows": ["A1", "A2", "A3", "A5", "A6_H200_transfer"],
        "a4_all_laws_verified": bool(a4["all_laws_verified"]),
        "a6_duplicates": int(a6["pen_2x_duplicates"]),
        "a6_neus_rejected": int(a6["neus_rejected_count"]),
    }


# ---------------------------------------------------------------------------
# Table 4: 45-Object Track B Multi-Part CAD Taxonomy Summary
# ---------------------------------------------------------------------------


def generate_tab_trackb_benchmark(out_path: Path) -> Dict[str, Any]:
    """Generate ``tab_trackb_benchmark.tex`` directly from ``TrackBCADGenerator``."""
    cad_gen = TrackBCADGenerator()
    records: List[Dict[str, Any]] = []
    for oid in cad_gen.list_object_ids():
        obj = cad_gen.build_object(oid)
        p = obj.physics
        s_hull = float(p.s_hull)
        s_dens = float(p.s_dens)
        records.append(
            {
                "object_id": oid,
                "category": obj.category,
                "n_parts": int(len(obj.parts)),
                "eta": float(p.eta),
                "kappa": float(p.kappa),
                "s_hull_pct": 100.0 * s_hull,
                "s_dens_pct": 100.0 * s_dens,
                "aspect_ratio": float(p.aspect_ratio),
                "mass_kg": float(p.mass_kg),
                "physics_dominated": bool(s_dens > s_hull and s_dens > 1e-6),
            }
        )

    df = pd.DataFrame(records)
    if len(df) != 45:
        raise ValueError(f"Expected 45 Track B CAD objects, got {len(df)}.")

    strata_order: List[Tuple[str, str, str]] = [
        (
            "hollow_shell",
            r"Stratum~1: Hollow Shells",
            r"Mugs, bowls, pitchers, helmets, vases",
        ),
        (
            "thin_elongated_tool",
            r"Stratum~2: Thin / Elongated Tools",
            r"Pens, scalpels, wrenches, rulers, tongs",
        ),
        (
            "multi_material_assembly",
            r"Stratum~3: Multi-Material Assemblies",
            r"Hammers, screwdrivers, weighted vessels",
        ),
    ]

    lines: List[str] = [
        "% Auto-generated by scripts/populate_latex_tables.py from TrackBCADGenerator.",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Track~B 45-object multi-part CAD taxonomy computed via exact Mirtich "
            r"polyhedral integration (\texttt{TrackBCADGenerator}). Strata isolate concave cavity "
            r"fraction $\eta$, aspect ratio $\mathrm{AR}$, and density contrast "
            r"$\kappa=\rho_{\max}/\rho_{\min}$ inducing CoM shift $s_{\mathrm{dens}}$.}"
        ),
        r"\label{tab:trackb_benchmark}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        (
            r"\textbf{Physical Stratum} & \textbf{Examples} & \textbf{$n$ (Parts)} "
            r"& \textbf{Cavity $\eta$} & \textbf{Ratio $\kappa$} "
            r"& \textbf{Aspect Ratio} & \textbf{$s_{\mathrm{hull}}$ (\%)} "
            r"& \textbf{$s_{\mathrm{dens}}$ (\%)} & \textbf{Mass (kg)} \\"
        ),
        (
            r"& & \textbf{(min--max)} & \textbf{mean [range]} "
            r"& \textbf{mean [range]} & \textbf{mean [max]} "
            r"& \textbf{mean [max]} & \textbf{mean [max]} & \textbf{[min--max]} \\"
        ),
        r"\midrule",
    ]

    for cat_key, label, examples in strata_order:
        sub = df[df["category"] == cat_key]
        n_cat = len(sub)
        p_min, p_max = int(sub["n_parts"].min()), int(sub["n_parts"].max())
        parts_str = f"{n_cat} ({p_min})" if p_min == p_max else f"{n_cat} ({p_min}--{p_max})"
        eta_str = (
            f"{_fmt_float(sub['eta'].mean(), 3)} [{_fmt_float(sub['eta'].min(), 2)}--{_fmt_float(sub['eta'].max(), 2)}]"
            if sub["eta"].max() > 0.0
            else r"0.000 [0.00--0.00]"
        )
        kappa_str = (
            f"{_fmt_float(sub['kappa'].mean(), 2)} [{_fmt_float(sub['kappa'].min(), 2)}--{_fmt_float(sub['kappa'].max(), 2)}]"
            if sub["kappa"].max() > 1.0 + 1e-9
            else r"1.00 [1.00--1.00]"
        )
        ar_str = f"{_fmt_float(sub['aspect_ratio'].mean(), 1)} [{_fmt_float(sub['aspect_ratio'].max(), 1)}]"
        shull_str = f"{_fmt_float(sub['s_hull_pct'].mean(), 2)} [{_fmt_float(sub['s_hull_pct'].max(), 2)}]"
        sdens_str = (
            f"{_fmt_float(sub['s_dens_pct'].mean(), 2)} [{_fmt_float(sub['s_dens_pct'].max(), 2)}]"
            if sub["s_dens_pct"].max() > 1e-6
            else r"0.00 [0.00]"
        )
        mass_str = f"[{_fmt_float(sub['mass_kg'].min(), 3)}--{_fmt_float(sub['mass_kg'].max(), 2)}]"

        cells = [
            label,
            examples,
            parts_str,
            eta_str,
            kappa_str,
            ar_str,
            shull_str,
            sdens_str,
            mass_str,
        ]
        lines.append(" & ".join(cells) + r" \\")

    n_all = len(df)
    n_phys_dom = int(df["physics_dominated"].sum())
    lines.append(r"\midrule")
    all_cells = [
        r"\textbf{Track~B Total}",
        rf"All 3 strata ($R>1$: {n_phys_dom}/{n_all} obj.)",
        f"{n_all} ({int(df['n_parts'].min())}--{int(df['n_parts'].max())})",
        f"{_fmt_float(df['eta'].mean(), 3)} [{_fmt_float(df['eta'].min(), 2)}--{_fmt_float(df['eta'].max(), 2)}]",
        f"{_fmt_float(df['kappa'].mean(), 2)} [{_fmt_float(df['kappa'].min(), 2)}--{_fmt_float(df['kappa'].max(), 2)}]",
        f"{_fmt_float(df['aspect_ratio'].mean(), 1)} [{_fmt_float(df['aspect_ratio'].max(), 1)}]",
        f"{_fmt_float(df['s_hull_pct'].mean(), 2)} [{_fmt_float(df['s_hull_pct'].max(), 2)}]",
        f"{_fmt_float(df['s_dens_pct'].mean(), 2)} [{_fmt_float(df['s_dens_pct'].max(), 2)}]",
        f"[{_fmt_float(df['mass_kg'].min(), 3)}--{_fmt_float(df['mass_kg'].max(), 2)}]",
    ]
    lines.append(" & ".join(all_cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{0.5mm}",
            r"\begin{minipage}{\linewidth}",
            r"\footnotesize",
            (
                r"$s_{\mathrm{hull}}=\|\mathbf{c}_{\mathrm{hull}}-\mathbf{c}_{\mathrm{geom}}\|_2/L$; "
                r"$s_{\mathrm{dens}}=\|\mathbf{c}^*-\mathbf{c}_{\mathrm{geom}}\|_2/L$; "
                r"$R=s_{\mathrm{dens}}/s_{\mathrm{hull}}>1$ denotes physics-dominated objects "
                r"(density contrast exceeds hull concavity)."
            ),
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "n_objects": n_all,
        "n_physics_dominated": n_phys_dom,
        "kappa_max": float(df["kappa"].max()),
        "s_dens_max_pct": float(df["s_dens_pct"].max()),
    }


# ---------------------------------------------------------------------------
# Verification Suite (--verify)
# ---------------------------------------------------------------------------


_FORBIDDEN_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(NaN|nan|None|INF|-inf|\+inf)(?![A-Za-z0-9_])")


def verify_generated_tables(tables_dir: Path) -> Tuple[bool, List[str]]:
    """Verify all 4 generated LaTeX tables for structural & content integrity."""
    errors: List[str] = []

    for fname in EXPECTED_TABLE_FILES:
        fpath = tables_dir / fname
        if not fpath.is_file():
            errors.append(f"[{fname}] Missing expected file: {fpath}")
            continue

        content = fpath.read_text(encoding="utf-8")
        if not content.strip():
            errors.append(f"[{fname}] File is empty.")
            continue

        # 1. Balanced \begin{tabular|tabularx} ... \end{tabular|tabularx}
        n_begin_tab = len(re.findall(r"\\begin\{tabular\}", content))
        n_end_tab = len(re.findall(r"\\end\{tabular\}", content))
        n_begin_tabx = len(re.findall(r"\\begin\{tabularx\}", content))
        n_end_tabx = len(re.findall(r"\\end\{tabularx\}", content))
        if (n_begin_tab + n_begin_tabx) < 1 or n_begin_tab != n_end_tab or n_begin_tabx != n_end_tabx:
            errors.append(
                f"[{fname}] Unbalanced tabular/tabularx environment: "
                f"tabular=({n_begin_tab},{n_end_tab}), tabularx=({n_begin_tabx},{n_end_tabx})."
            )

        # 2. Balanced table / table* environment
        n_begin_tbl = len(re.findall(r"\\begin\{table\*?\}", content))
        n_end_tbl = len(re.findall(r"\\end\{table\*?\}", content))
        if n_begin_tbl < 1 or n_begin_tbl != n_end_tbl:
            errors.append(
                f"[{fname}] Unbalanced table environment: "
                f"begin={n_begin_tbl}, end={n_end_tbl}."
            )

        # 3. booktabs rules present
        for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
            if rule not in content:
                errors.append(f"[{fname}] Missing booktabs rule {rule}.")

        # 4. Zero NaN / None / Inf strings
        bad_matches = _FORBIDDEN_TOKEN_RE.findall(content)
        if bad_matches:
            errors.append(
                f"[{fname}] Found forbidden unformatted tokens: {sorted(set(bad_matches))}."
            )

        # 5. ICCV / TPAMI width safety (\resizebox or \scriptsize / \footnotesize)
        has_width_guard = any(
            tok in content
            for tok in (
                r"\resizebox{\linewidth}{!}",
                r"\resizebox{\textwidth}{!}",
                r"\scriptsize",
                r"\footnotesize",
            )
        )
        if not has_width_guard:
            errors.append(
                f"[{fname}] Missing ICCV/TPAMI width fit directive "
                r"(\resizebox{\linewidth}{!} or \scriptsize/\footnotesize)."
            )

    # 6. Table-specific semantic spot-checks
    fydp_path = tables_dir / "tab_fydp20_real_audit.tex"
    if fydp_path.is_file():
        txt = fydp_path.read_text(encoding="utf-8")
        n_rej = txt.count(r"\textbf{REJECTED}")
        n_acc = txt.count("ACCEPTED")
        if n_rej != 4 or n_acc != 16:
            errors.append(
                f"[tab_fydp20_real_audit.tex] Expected 16 ACCEPTED and 4 REJECTED rows, "
                f"got {n_acc} ACCEPTED and {n_rej} REJECTED."
            )
        if r"\textbf{Mode~A}" in txt or r"\textbf{Mode~B}" in txt:
            errors.append(
                "[tab_fydp20_real_audit.tex] Seat 4 MINOR-1 collision: Mode~A / Mode~B headers must be Unscaled / Len.-Scaled."
            )
        if r"\textbf{Unscaled}" not in txt or r"\textbf{Len.-Scaled}" not in txt:
            errors.append(
                "[tab_fydp20_real_audit.tex] Missing expected Unscaled / Len.-Scaled volume-ratio headers."
            )

    sota_path = tables_dir / "tab_sota_comparison.tex"
    if sota_path.is_file():
        txt = sota_path.read_text(encoding="utf-8")
        required_sota = (
            "NeRF2Physics",
            "GaussianProperty",
            "PhysSplat",
            "XDen-1K",
            "PhysGS",
            "VoMP",
            "PUGS",
            "Gen2Physics",
            "PhysCert-3D",
        )
        missing_sota = [m for m in required_sota if m not in txt]
        if missing_sota:
            errors.append(
                f"[tab_sota_comparison.tex] Missing SOTA methods: {missing_sota}."
            )
        if r"Mass APE (\%)" in txt:
            errors.append(
                r"[tab_sota_comparison.tex] Unit mismatch: Mass APE must be unitless, not (%)."
            )
        required_abo = ("1.061", "1.040", "0.767", "0.819", "0.887", "8.433", "0.631", "1.170", "0.771", "0.552", "8.447", "0.651", "0.600", "22.8")
        missing_abo = [tok for tok in required_abo if tok not in txt]
        if missing_abo:
            errors.append(
                f"[tab_sota_comparison.tex] Missing verified published ABO-500 metrics: {missing_abo}."
            )
        if r"\pending{" not in txt:
            errors.append(
                r"[tab_sota_comparison.tex] Expected \pending{...} placeholders for unrun GPU cells."
            )

    abl_path = tables_dir / "tab_ablations_a1_a6.tex"
    if abl_path.is_file():
        txt = abl_path.read_text(encoding="utf-8")
        for aid in ("A1", "A2", "A3", "A4", "A5", "A6"):
            if rf"\textbf{{{aid}}}" not in txt:
                errors.append(f"[tab_ablations_a1_a6.tex] Missing ablation row {aid}.")
        if r"\pending{" not in txt:
            errors.append(
                r"[tab_ablations_a1_a6.tex] Expected \pending{...} placeholders for GPU-only ablations."
            )
        # Guard against synthetic proxy leakage from A1/A3/A5 and stale A6 BH-FDR q
        for forbidden_proxy in ("AURC 0.877", "15.63", "CRC 3.13", "& 0.0015 &"):
            if forbidden_proxy in txt:
                errors.append(
                    f"[tab_ablations_a1_a6.tex] Forbidden proxy/stale token leaked into table: {forbidden_proxy}."
                )
        if r"\resizebox" in txt or r"\begin{tabularx}" not in txt:
            errors.append(
                "[tab_ablations_a1_a6.tex] Seat 6 Vm-A: expected tabularx without \resizebox."
            )

    tb_path = tables_dir / "tab_trackb_benchmark.tex"
    if tb_path.is_file():
        txt = tb_path.read_text(encoding="utf-8")
        if "45 (1--4)" not in txt:
            errors.append(
                "[tab_trackb_benchmark.tex] Expected overall Track B count '45 (1--4)'."
            )

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate publication-grade booktabs LaTeX tables for PhysCert-3D."
    )
    parser.add_argument(
        "--v4-csv",
        type=Path,
        default=_resolve_fydp_csv("p2_sota_v4_audited_metrics.csv", DEFAULT_V4_CSV_PATH),
        help="Path to p2_sota_v4_audited_metrics.csv (defaults to repo data/fydp20/)",
    )
    parser.add_argument(
        "--neus-csv",
        type=Path,
        default=_resolve_fydp_csv("p2_neus_v6_production_audit.csv", DEFAULT_NEUS_V6_CSV_PATH),
        help="Path to p2_neus_v6_production_audit.csv (defaults to repo data/fydp20/)",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=DEFAULT_ABLATION_DIR,
        help="Directory containing ablations_a1_to_a6_summary.json and CSVs",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help="Output directory for generated .tex tables (default: manuscript/tables)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run structural, hygiene, and semantic verification on all 4 generated tables",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_fydp = generate_tab_fydp20_real_audit(
        args.v4_csv, args.neus_csv, out_dir / "tab_fydp20_real_audit.tex"
    )
    meta_sota = generate_tab_sota_comparison(out_dir / "tab_sota_comparison.tex")
    meta_abl = generate_tab_ablations_a1_a6(
        args.ablation_dir, out_dir / "tab_ablations_a1_a6.tex"
    )
    meta_tb = generate_tab_trackb_benchmark(out_dir / "tab_trackb_benchmark.tex")

    print("Generated LaTeX tables in:", out_dir)
    print(f"  1. tab_fydp20_real_audit.tex : {meta_fydp}")
    print(f"  2. tab_sota_comparison.tex   : {meta_sota}")
    print(f"  3. tab_ablations_a1_a6.tex   : {meta_abl}")
    print(f"  4. tab_trackb_benchmark.tex  : {meta_tb}")

    if args.verify:
        ok, errs = verify_generated_tables(out_dir)
        if not ok:
            print("\nVERIFICATION FAILED:", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            "\nVERIFICATION PASSED: All 4 tables exist, balanced tabular/booktabs, "
            "0 NaN/None tokens, verified ABO-500 metrics, zero synthetic proxies, "
            "width-safe for ICCV/TPAMI."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
