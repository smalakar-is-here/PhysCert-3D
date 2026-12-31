"""Track A FYDP-20 Real Data Adapter for PhysCert-3D (CRC-PhysRoute).

Loads, validates, and merges the two real audited FYDP-20 production CSVs:
  1. ``p2_sota_v4_audited_metrics.csv`` (20 targets = 10 physical objects x 2 lenses,
     SHA-256 duplicate audit, 1D balance-jig readings for pen/highlighter/scissor,
     water-displacement physical volumes, Mode A / Mode B volume inflation ratios).
  2. ``p2_neus_v6_production_audit.csv`` (20 targets, NeuS v6 4-gate visual
     certification metrics: IoU, SoliditySim, Aspect-Ratio Error, Edge-F1, and
     exact 16/20 ACCEPTED vs 4/20 REJECTED verdicts).

Converts the merged real data into:
  - Standardized ``CRC-PhysRoute`` non-conformity vectors:
      ``z(M) = [1 - IoU, 1 - SoliditySim, AR_Err, 1 - EdgeF1, FSVR, sigma_mv]^T``
    strictly preserving measured vs. unmeasured provenance (zero fabricated numbers;
    unmeasured ``FSVR`` and ``sigma_mv`` slots are tracked via an explicit boolean
    ``measured_feature_mask`` unless supplied from live geometry/ray runs).
  - Object-clustered DataFrames (``cluster_col='object'``, ``n=10`` independent
    physical objects) ready for object-level nested CV and block-bootstrap
    inference without lens pseudoreplication.
  - An immediate real-data audit summary covering SHA-256 deduplication, the exact
    NeuS v6 16/20 accept vs. 4/20 reject breakdown, v4 volume inflation ratios,
    and 1D balance-jig CoM errors.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from physcert3d.certifier.crc_physroute import (
    FEATURE_NAMES,
    NUM_FEATURES,
    build_nonconformity_vector,
)

__all__ = [
    "DEFAULT_V4_CSV_PATH",
    "DEFAULT_NEUS_V6_CSV_PATH",
    "resolve_fydp20_csv_path",
    "EXPECTED_N_TARGETS",
    "EXPECTED_N_OBJECTS",
    "EXPECTED_LENSES",
    "BALANCE_JIG_OBJECTS",
    "NEUS_V6_GATE_THRESHOLDS",
    "MEASURED_4D_FEATURE_NAMES",
    "FYDP20CRCBundle",
    "load_sota_v4_audited_csv",
    "load_neus_v6_audit_csv",
    "load_and_merge_fydp20",
    "build_object_clustered_dataframe",
    "to_crc_physroute_bundle",
    "run_real_data_audit_summary",
    "format_audit_summary_report",
]

_REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def resolve_fydp20_csv_path(filename: str) -> Path:
    """Resolve a bundled FYDP-20 audited CSV portably across local, H200, and Kaggle runs.

    Search order:
      1. ``PHYSCERT3D_FYDP20_DIR`` environment variable (if set and file exists)
      2. Repo-relative ``data/fydp20/<filename>``
      3. Repo-relative ``results/<filename>``
      4. Default repo-relative ``data/fydp20/<filename>`` (for informative error messages)
    """
    env_dir = os.environ.get("PHYSCERT3D_FYDP20_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / filename)
    candidates.extend(
        [
            _REPO_ROOT / "data" / "fydp20" / filename,
            _REPO_ROOT / "results" / filename,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return _REPO_ROOT / "data" / "fydp20" / filename


DEFAULT_V4_CSV_PATH: Path = resolve_fydp20_csv_path("p2_sota_v4_audited_metrics.csv")
DEFAULT_NEUS_V6_CSV_PATH: Path = resolve_fydp20_csv_path("p2_neus_v6_production_audit.csv")

EXPECTED_N_TARGETS: int = 20
EXPECTED_N_OBJECTS: int = 10
EXPECTED_LENSES: tuple[str, str] = ("1x", "2x")
BALANCE_JIG_OBJECTS: frozenset[str] = frozenset({"pen", "highlighter", "scissor"})

NEUS_V6_GATE_THRESHOLDS: Mapping[str, float] = {
    "iou_min": 0.72,
    "solidity_sim_min": 0.85,
    "aspect_ratio_err_max": 0.22,
    "edge_f1_min": 0.65,
}

MEASURED_4D_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES[:4]

_NOT_MEASURED_TOKENS: frozenset[str] = frozenset(
    {"", "not_measured", "na", "n/a", "nan", "none", "null"}
)

_REQUIRED_V4_COLUMNS: tuple[str, ...] = (
    "target_id",
    "object",
    "lens",
    "overall_status",
    "mesh_generated",
    "watertight",
    "geometry_validated_3d_scan",
    "view_coverage_status",
    "confidence_tier",
    "photos_inspected",
    "valid_unique_photos",
    "exact_sha256_duplicates",
    "views_used_total",
    "train_views",
    "val_views",
    "test_views",
    "elevations_deg",
    "azimuth_count",
    "segmentation_family",
    "camera_mode",
    "benchmark_train_iou",
    "benchmark_val_iou",
    "benchmark_heldout_test_mean_iou",
    "benchmark_heldout_test_median_iou",
    "production_all_views_fit_iou_NOT_HELDOUT",
    "vertices",
    "faces",
    "connected_components",
    "genus",
    "mode_a_rig_extents_mm",
    "mode_b_length_scaled_extents_mm",
    "mode_a_unconstrained_volume_ml",
    "mode_b_length_scaled_volume_ml",
    "physical_volume_ml",
    "mode_a_volume_ratio",
    "mode_a_volume_rel_error_pct",
    "mode_b_length_scaled_volume_ratio",
    "uniform_com_axial_cm",
    "exp_balance_x_cm",
    "com_abs_error_uniform_cm",
    "runtime_s",
)

_REQUIRED_NEUS_V6_COLUMNS: tuple[str, ...] = (
    "target_id",
    "object",
    "lens",
    "verdict",
    "unique_photos_used",
    "ref_photo",
    "ref_elevation_deg",
    "production_match_iou",
    "solidity_sim",
    "aspect_ratio_err",
    "edge_f1",
    "rejection_reasons",
    "vertices",
    "faces",
    "watertight",
    "runtime_s",
)


@dataclass(frozen=True)
class FYDP20CRCBundle:
    """Standardized CRC-PhysRoute data bundle for Track A FYDP-20 real targets.

    Attributes
    ----------
    merged_df : pd.DataFrame
        Target-level (20-row) merged audit DataFrame containing all real v4 and
        NeuS v6 columns plus standardized ``z_*`` non-conformity columns.
    object_clustered_df : pd.DataFrame
        Object-level (10-row) DataFrame indexed by independent physical object
        (``cluster_col='object'``), eliminating 1x/2x lens pseudoreplication.
    cluster_col : str
        Name of the independent cluster identifier column (default ``'object'``).
    n_objects : int
        Number of independent physical objects (10 for FYDP-20).
    n_targets : int
        Total number of (object, lens) targets (20 for FYDP-20).
    target_ids : tuple[str, ...]
        Ordered 20-element tuple of ``target_id`` strings aligned to ``z_matrix_6d``.
    objects : tuple[str, ...]
        Ordered 20-element tuple of cluster labels (``object``) aligned to ``z_matrix_6d``.
    lenses : tuple[str, ...]
        Ordered 20-element tuple of lens labels (``'1x'`` or ``'2x'``).
    z_matrix_6d : np.ndarray of shape (n_targets, 6)
        Standardized 6-feature ``CRC-PhysRoute`` non-conformity matrix:
        ``[1-IoU, 1-SoliditySim, AR_Err, 1-EdgeF1, FSVR, sigma_mv]``.
        Unmeasured columns (``FSVR``, ``sigma_mv`` when not supplied via
        ``extra_geometry_metrics``) are zero-padded strictly as neutral
        placeholders and explicitly flagged ``False`` in ``measured_feature_mask``.
    z_matrix_4d_measured : np.ndarray of shape (n_targets, 4)
        Strictly measured 4-feature NeuS v6 non-conformity matrix
        ``[1-IoU, 1-SoliditySim, AR_Err, 1-EdgeF1]`` with zero placeholders.
    measured_feature_mask : np.ndarray of shape (n_targets, 6), dtype=bool
        Boolean provenance mask indicating which entries of ``z_matrix_6d`` come
        from real empirical measurements (``True``) vs. unmeasured slots (``False``).
    topo_ok : np.ndarray of shape (n_targets,), dtype=bool
        Topological validity gate ``T(M)`` (watertight NeuS v6 mesh and
        single-component watertight genus-0 v4 mesh).
    neus_v6_accepted : np.ndarray of shape (n_targets,), dtype=bool
        Exact NeuS v6 4-gate certification verdict (16 True / 4 False).
    iou_source : str
        Source column used for the ``1-IoU`` coordinate (``'neus_v6'`` or
        ``'v4_heldout_test'``).
    """

    merged_df: pd.DataFrame
    object_clustered_df: pd.DataFrame
    cluster_col: str
    n_objects: int
    n_targets: int
    target_ids: tuple[str, ...]
    objects: tuple[str, ...]
    lenses: tuple[str, ...]
    z_matrix_6d: NDArray[np.float64]
    z_matrix_4d_measured: NDArray[np.float64]
    measured_feature_mask: NDArray[np.bool_]
    topo_ok: NDArray[np.bool_]
    neus_v6_accepted: NDArray[np.bool_]
    iou_source: str


def _parse_nullable_float(series: pd.Series) -> pd.Series:
    """Parse numeric strings while converting ``NOT_MEASURED`` tokens to ``np.nan``."""
    cleaned = series.astype(str).str.strip()
    is_missing = cleaned.str.lower().isin(_NOT_MEASURED_TOKENS)
    numeric = pd.to_numeric(cleaned.mask(is_missing, np.nan), errors="raise")
    return numeric.astype(np.float64)


def _parse_bool_series(series: pd.Series, col_name: str) -> pd.Series:
    """Strictly parse boolean CSV columns."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    invalid = sorted(set(normalized.unique()) - set(mapping.keys()))
    if invalid:
        raise ValueError(
            f"Column {col_name!r} contains non-boolean values: {invalid}"
        )
    return normalized.map(mapping).astype(bool)


def _parse_float_tuple_series(series: pd.Series, col_name: str) -> pd.Series:
    """Parse JSON list strings (e.g. ``'[67.46, 65.92, 59.88]'``) into float tuples."""
    parsed: list[tuple[float, ...]] = []
    for idx, raw in enumerate(series.tolist()):
        try:
            obj = json.loads(str(raw))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse JSON list in column {col_name!r} at row {idx}: {raw!r}"
            ) from exc
        if not isinstance(obj, list):
            raise ValueError(
                f"Expected JSON list in column {col_name!r} at row {idx}, got {type(obj).__name__}"
            )
        parsed.append(tuple(float(v) for v in obj))
    return pd.Series(parsed, index=series.index, dtype=object)


def _validate_required_columns(
    df: pd.DataFrame, required: Sequence[str], source_label: str
) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(
            f"{source_label} is missing required columns: {missing}"
        )


def load_sota_v4_audited_csv(
    csv_path: Path | str = DEFAULT_V4_CSV_PATH,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Load and validate ``p2_sota_v4_audited_metrics.csv`` with zero fabrication."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"SOTA v4 audited CSV not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    _validate_required_columns(df, _REQUIRED_V4_COLUMNS, f"SOTA v4 CSV ({path.name})")

    out = df.copy()
    for col in ("target_id", "object", "lens", "overall_status", "view_coverage_status",
                "confidence_tier", "segmentation_family", "camera_mode"):
        out[col] = out[col].astype(str).str.strip()

    for col in ("mesh_generated", "watertight", "geometry_validated_3d_scan"):
        out[col] = _parse_bool_series(out[col], col)

    int_cols = (
        "photos_inspected",
        "valid_unique_photos",
        "exact_sha256_duplicates",
        "views_used_total",
        "train_views",
        "val_views",
        "test_views",
        "azimuth_count",
        "vertices",
        "faces",
        "connected_components",
    )
    for col in int_cols:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.int64)

    float_cols = (
        "benchmark_train_iou",
        "benchmark_val_iou",
        "benchmark_heldout_test_mean_iou",
        "benchmark_heldout_test_median_iou",
        "production_all_views_fit_iou_NOT_HELDOUT",
        "genus",
        "mode_a_unconstrained_volume_ml",
        "mode_b_length_scaled_volume_ml",
        "physical_volume_ml",
        "mode_a_volume_ratio",
        "mode_a_volume_rel_error_pct",
        "mode_b_length_scaled_volume_ratio",
        "uniform_com_axial_cm",
        "exp_balance_x_cm",
        "com_abs_error_uniform_cm",
        "runtime_s",
    )
    for col in float_cols:
        out[col] = _parse_nullable_float(out[col])

    out["elevations_deg_list"] = _parse_float_tuple_series(
        out["elevations_deg"], "elevations_deg"
    )
    out["mode_a_rig_extents_mm_tuple"] = _parse_float_tuple_series(
        out["mode_a_rig_extents_mm"], "mode_a_rig_extents_mm"
    )
    out["mode_b_length_scaled_extents_mm_tuple"] = _parse_float_tuple_series(
        out["mode_b_length_scaled_extents_mm"], "mode_b_length_scaled_extents_mm"
    )
    out["mode_a_length_mm"] = out["mode_a_rig_extents_mm_tuple"].apply(
        lambda t: float(t[0])
    )
    out["mode_b_length_mm"] = out["mode_b_length_scaled_extents_mm_tuple"].apply(
        lambda t: float(t[0])
    )

    # Derived real audit flags (strictly deterministic functions of CSV columns)
    out["has_sha256_duplicates"] = out["exact_sha256_duplicates"] > 0
    out["sha256_duplicate_rate"] = (
        out["exact_sha256_duplicates"] / out["photos_inspected"].astype(np.float64)
    )
    out["has_physical_volume"] = out["physical_volume_ml"].notna()
    out["has_balance_jig_reading"] = (
        out["exp_balance_x_cm"].notna() & out["com_abs_error_uniform_cm"].notna()
    )
    out["com_norm_error_uniform_pct"] = (
        100.0 * out["com_abs_error_uniform_cm"] / (out["mode_b_length_mm"] / 10.0)
    )

    if strict:
        if len(out) != EXPECTED_N_TARGETS:
            raise ValueError(
                f"Expected exact {EXPECTED_N_TARGETS} targets in v4 CSV, got {len(out)}."
            )
        if out["target_id"].nunique() != EXPECTED_N_TARGETS:
            raise ValueError("Duplicate target_id detected in SOTA v4 CSV.")
        if out["object"].nunique() != EXPECTED_N_OBJECTS:
            raise ValueError(
                f"Expected exact {EXPECTED_N_OBJECTS} objects in v4 CSV, "
                f"got {out['object'].nunique()}."
            )
        accounting_ok = (
            out["photos_inspected"]
            == out["valid_unique_photos"] + out["exact_sha256_duplicates"]
        )
        if not bool(accounting_ok.all()):
            bad = out.loc[~accounting_ok, "target_id"].tolist()
            raise ValueError(
                f"SHA-256 photo accounting mismatch on targets: {bad}"
            )
        views_ok = (
            out["views_used_total"]
            == out["train_views"] + out["val_views"] + out["test_views"]
        )
        if not bool(views_ok.all()):
            bad = out.loc[~views_ok, "target_id"].tolist()
            raise ValueError(f"Train/val/test view split sum mismatch on targets: {bad}")

    return out


def load_neus_v6_audit_csv(
    csv_path: Path | str = DEFAULT_NEUS_V6_CSV_PATH,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Load and validate ``p2_neus_v6_production_audit.csv`` with 4-gate checks."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"NeuS v6 production audit CSV not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    _validate_required_columns(
        df, _REQUIRED_NEUS_V6_COLUMNS, f"NeuS v6 CSV ({path.name})"
    )

    out = df.copy()
    for col in ("target_id", "object", "lens", "verdict", "ref_photo", "rejection_reasons"):
        out[col] = out[col].astype(str).str.strip()

    out["unique_photos_used"] = pd.to_numeric(
        out["unique_photos_used"], errors="raise"
    ).astype(np.int64)
    out["ref_elevation_deg"] = pd.to_numeric(
        out["ref_elevation_deg"], errors="raise"
    ).astype(np.float64)

    for col in (
        "production_match_iou",
        "solidity_sim",
        "aspect_ratio_err",
        "edge_f1",
        "runtime_s",
    ):
        out[col] = _parse_nullable_float(out[col])

    for col in ("vertices", "faces"):
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.int64)

    out["watertight"] = _parse_bool_series(out["watertight"], "watertight")
    out["accepted"] = out["verdict"] == "ACCEPTED"

    # Explicit 4-gate threshold checks
    out["gate_iou_pass"] = (
        out["production_match_iou"] >= NEUS_V6_GATE_THRESHOLDS["iou_min"]
    )
    out["gate_solidity_pass"] = (
        out["solidity_sim"] >= NEUS_V6_GATE_THRESHOLDS["solidity_sim_min"]
    )
    out["gate_ar_pass"] = (
        out["aspect_ratio_err"] <= NEUS_V6_GATE_THRESHOLDS["aspect_ratio_err_max"]
    )
    out["gate_edge_f1_pass"] = (
        out["edge_f1"] >= NEUS_V6_GATE_THRESHOLDS["edge_f1_min"]
    )
    out["all_4_gates_pass"] = (
        out["gate_iou_pass"]
        & out["gate_solidity_pass"]
        & out["gate_ar_pass"]
        & out["gate_edge_f1_pass"]
    )
    out["n_gates_failed"] = (
        (~out["gate_iou_pass"]).astype(np.int64)
        + (~out["gate_solidity_pass"]).astype(np.int64)
        + (~out["gate_ar_pass"]).astype(np.int64)
        + (~out["gate_edge_f1_pass"]).astype(np.int64)
    )

    if strict:
        if len(out) != EXPECTED_N_TARGETS:
            raise ValueError(
                f"Expected exact {EXPECTED_N_TARGETS} targets in NeuS v6 CSV, got {len(out)}."
            )
        if out["target_id"].nunique() != EXPECTED_N_TARGETS:
            raise ValueError("Duplicate target_id detected in NeuS v6 CSV.")
        invalid_verdicts = set(out["verdict"].unique()) - {"ACCEPTED", "REJECTED"}
        if invalid_verdicts:
            raise ValueError(f"Unexpected NeuS v6 verdicts: {sorted(invalid_verdicts)}")
        verdict_matches_gates = out["accepted"] == out["all_4_gates_pass"]
        if not bool(verdict_matches_gates.all()):
            bad = out.loc[~verdict_matches_gates, "target_id"].tolist()
            raise ValueError(
                f"NeuS v6 verdict disagrees with 4-gate threshold check on targets: {bad}"
            )

    return out


def load_and_merge_fydp20(
    v4_csv_path: Path | str = DEFAULT_V4_CSV_PATH,
    neus_v6_csv_path: Path | str = DEFAULT_NEUS_V6_CSV_PATH,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Load and strictly 1-to-1 merge both audited FYDP-20 real CSVs.

    Returns a 20-row DataFrame (10 physical objects x 2 lenses) with unambiguous
    column names: shared geometry/runtime fields are prefixed with ``v4_`` or
    ``neus_v6_``, while unique domain columns retain their audited names.
    """
    v4_df = load_sota_v4_audited_csv(v4_csv_path, strict=strict)
    neus_df = load_neus_v6_audit_csv(neus_v6_csv_path, strict=strict)

    # Rename overlapping / NeuS-v6-specific columns cleanly before merge
    v4_renamed = v4_df.rename(
        columns={
            "vertices": "v4_vertices",
            "faces": "v4_faces",
            "watertight": "v4_watertight",
            "runtime_s": "v4_runtime_s",
        }
    )
    neus_renamed = neus_df.rename(
        columns={
            "verdict": "neus_v6_verdict",
            "accepted": "neus_v6_accepted",
            "unique_photos_used": "neus_v6_unique_photos_used",
            "ref_photo": "neus_v6_ref_photo",
            "ref_elevation_deg": "neus_v6_ref_elevation_deg",
            "production_match_iou": "neus_v6_production_match_iou",
            "solidity_sim": "neus_v6_solidity_sim",
            "aspect_ratio_err": "neus_v6_aspect_ratio_err",
            "edge_f1": "neus_v6_edge_f1",
            "rejection_reasons": "neus_v6_rejection_reasons",
            "vertices": "neus_v6_vertices",
            "faces": "neus_v6_faces",
            "watertight": "neus_v6_watertight",
            "runtime_s": "neus_v6_runtime_s",
            "gate_iou_pass": "neus_v6_gate_iou_pass",
            "gate_solidity_pass": "neus_v6_gate_solidity_pass",
            "gate_ar_pass": "neus_v6_gate_ar_pass",
            "gate_edge_f1_pass": "neus_v6_gate_edge_f1_pass",
            "all_4_gates_pass": "neus_v6_all_4_gates_pass",
            "n_gates_failed": "neus_v6_n_gates_failed",
        }
    )

    merged = pd.merge(
        v4_renamed,
        neus_renamed,
        on=["target_id", "object", "lens"],
        how="inner",
        validate="one_to_one",
    )

    if strict:
        if len(merged) != EXPECTED_N_TARGETS:
            raise ValueError(
                f"1-to-1 merge yielded {len(merged)} rows instead of {EXPECTED_N_TARGETS}."
            )
        lens_counts = merged.groupby("object")["lens"].apply(lambda s: tuple(sorted(s)))
        bad_objects = lens_counts[lens_counts != EXPECTED_LENSES].index.tolist()
        if bad_objects:
            raise ValueError(
                f"Expected exact paired lenses {EXPECTED_LENSES} per object; "
                f"mismatch on objects: {bad_objects}"
            )
        measured_balance_objs = frozenset(
            merged.loc[merged["has_balance_jig_reading"], "object"].unique().tolist()
        )
        if measured_balance_objs != BALANCE_JIG_OBJECTS:
            raise ValueError(
                f"Expected 1D balance-jig readings on {sorted(BALANCE_JIG_OBJECTS)}, "
                f"found {sorted(measured_balance_objs)}."
            )

    # Topological gate T(M): watertight single-component genus-0 v4 & watertight NeuS v6
    merged["topo_ok"] = (
        merged["v4_watertight"]
        & (merged["connected_components"] == 1)
        & (merged["genus"] == 0.0)
        & merged["neus_v6_watertight"]
    )
    # Explicit track/cluster metadata
    merged["track"] = "Track_A_FYDP20"
    merged["cluster_id"] = merged["object"]

    return merged.reset_index(drop=True)


def build_object_clustered_dataframe(
    merged_df: pd.DataFrame,
    *,
    cluster_col: str = "object",
) -> pd.DataFrame:
    """Aggregate the 20 target rows into an object-clustered DataFrame (n=10 objects).

    Each row represents one independent physical object, pairing its ``1x`` and
    ``2x`` lens captures so downstream cluster bootstrap, object-level GroupKFold,
    and paired lens contrasts never suffer from pseudoreplication.
    """
    if cluster_col not in merged_df.columns:
        raise KeyError(f"cluster_col {cluster_col!r} not found in merged_df.")

    records: list[dict[str, Any]] = []
    for obj_name, grp in merged_df.groupby(cluster_col, sort=False):
        grp_by_lens = grp.set_index("lens")
        row_1x = grp_by_lens.loc["1x"] if "1x" in grp_by_lens.index else None
        row_2x = grp_by_lens.loc["2x"] if "2x" in grp_by_lens.index else None

        phys_vol = grp["physical_volume_ml"].dropna()
        exp_bal = grp["exp_balance_x_cm"].dropna()

        rec: dict[str, Any] = {
            cluster_col: str(obj_name),
            "n_lenses": int(len(grp)),
            "target_ids": tuple(grp["target_id"].tolist()),
            "photos_inspected_total": int(grp["photos_inspected"].sum()),
            "valid_unique_photos_total": int(grp["valid_unique_photos"].sum()),
            "exact_sha256_duplicates_total": int(grp["exact_sha256_duplicates"].sum()),
            "has_sha256_duplicates": bool(grp["has_sha256_duplicates"].any()),
            "neus_v6_accepted_count": int(grp["neus_v6_accepted"].sum()),
            "neus_v6_rejected_count": int((~grp["neus_v6_accepted"]).sum()),
            "neus_v6_all_lenses_accepted": bool(grp["neus_v6_accepted"].all()),
            "neus_v6_accept_rate": float(grp["neus_v6_accepted"].mean()),
            "neus_v6_iou_mean": float(grp["neus_v6_production_match_iou"].mean()),
            "neus_v6_solidity_mean": float(grp["neus_v6_solidity_sim"].mean()),
            "neus_v6_ar_err_mean": float(grp["neus_v6_aspect_ratio_err"].mean()),
            "neus_v6_edge_f1_mean": float(grp["neus_v6_edge_f1"].mean()),
            "v4_heldout_test_iou_mean": float(
                grp["benchmark_heldout_test_mean_iou"].mean()
            ),
            "has_physical_volume": bool(grp["has_physical_volume"].all()),
            "physical_volume_ml": float(phys_vol.iloc[0]) if len(phys_vol) > 0 else np.nan,
            "mode_a_volume_ratio_mean": float(grp["mode_a_volume_ratio"].mean())
            if grp["mode_a_volume_ratio"].notna().any()
            else np.nan,
            "mode_b_volume_ratio_mean": float(
                grp["mode_b_length_scaled_volume_ratio"].mean()
            )
            if grp["mode_b_length_scaled_volume_ratio"].notna().any()
            else np.nan,
            "has_balance_jig_reading": bool(grp["has_balance_jig_reading"].all()),
            "exp_balance_x_cm": float(exp_bal.iloc[0]) if len(exp_bal) > 0 else np.nan,
            "com_abs_error_uniform_cm_mean": float(
                grp["com_abs_error_uniform_cm"].mean()
            )
            if grp["com_abs_error_uniform_cm"].notna().any()
            else np.nan,
            "topo_ok_all_lenses": bool(grp["topo_ok"].all()),
            # Paired 1x vs 2x columns for direct within-object contrasts
            "neus_v6_accepted_1x": bool(row_1x["neus_v6_accepted"])
            if row_1x is not None
            else False,
            "neus_v6_accepted_2x": bool(row_2x["neus_v6_accepted"])
            if row_2x is not None
            else False,
            "neus_v6_iou_1x": float(row_1x["neus_v6_production_match_iou"])
            if row_1x is not None
            else np.nan,
            "neus_v6_iou_2x": float(row_2x["neus_v6_production_match_iou"])
            if row_2x is not None
            else np.nan,
            "neus_v6_edge_f1_1x": float(row_1x["neus_v6_edge_f1"])
            if row_1x is not None
            else np.nan,
            "neus_v6_edge_f1_2x": float(row_2x["neus_v6_edge_f1"])
            if row_2x is not None
            else np.nan,
        }
        records.append(rec)

    return pd.DataFrame(records)


def to_crc_physroute_bundle(
    merged_df: pd.DataFrame,
    *,
    iou_source: str = "neus_v6",
    extra_geometry_metrics: Mapping[str, Mapping[str, float]] | None = None,
    cluster_col: str = "object",
) -> FYDP20CRCBundle:
    """Convert merged FYDP-20 real data into standardized ``CRC-PhysRoute`` inputs.

    Parameters
    ----------
    merged_df : pd.DataFrame
        Output of :func:`load_and_merge_fydp20`.
    iou_source : {'neus_v6', 'v4_heldout_test'}, default='neus_v6'
        Which real audited IoU column populates the ``1-IoU`` coordinate.
        ``'neus_v6'`` uses ``neus_v6_production_match_iou`` (consistent with the
        other three NeuS v6 visual gates); ``'v4_heldout_test'`` uses
        ``benchmark_heldout_test_mean_iou``.
    extra_geometry_metrics : Mapping[str, Mapping[str, float]], optional
        Optional real measurements keyed by ``target_id`` supplying ``'fsvr'``
        and/or ``'sigma_mv'`` once computed by Stage 1 ray/reprojection pipelines.
        Any omitted entry remains strictly unmeasured (zero-padded in ``z_matrix_6d``
        with ``measured_feature_mask[i, j] == False`` and ``np.nan`` in raw
        DataFrame columns ``fsvr_measured`` / ``sigma_mv_measured``).
    cluster_col : str, default='object'
        Independent object cluster column name (``n=10`` objects).
    """
    if iou_source == "neus_v6":
        iou_col = "neus_v6_production_match_iou"
    elif iou_source == "v4_heldout_test":
        iou_col = "benchmark_heldout_test_mean_iou"
    else:
        raise ValueError(
            f"iou_source must be 'neus_v6' or 'v4_heldout_test', got {iou_source!r}"
        )

    if cluster_col not in merged_df.columns:
        raise KeyError(f"cluster_col {cluster_col!r} not found in merged_df.")

    df_out = merged_df.copy().reset_index(drop=True)
    n_rows = len(df_out)
    z_6d = np.zeros((n_rows, NUM_FEATURES), dtype=np.float64)
    z_4d = np.zeros((n_rows, 4), dtype=np.float64)
    measured_mask = np.zeros((n_rows, NUM_FEATURES), dtype=bool)
    fsvr_raw = np.full(n_rows, np.nan, dtype=np.float64)
    sigma_mv_raw = np.full(n_rows, np.nan, dtype=np.float64)

    extra = extra_geometry_metrics or {}

    for i, row in df_out.iterrows():
        tid = str(row["target_id"])
        iou_val = float(row[iou_col])
        sol_val = float(row["neus_v6_solidity_sim"])
        ar_val = float(row["neus_v6_aspect_ratio_err"])
        edge_val = float(row["neus_v6_edge_f1"])

        tid_extra = extra.get(tid, {})
        has_fsvr = "fsvr" in tid_extra and np.isfinite(tid_extra["fsvr"])
        has_sigma_mv = "sigma_mv" in tid_extra and np.isfinite(tid_extra["sigma_mv"])

        fsvr_val = float(tid_extra["fsvr"]) if has_fsvr else 0.0
        sigma_mv_val = float(tid_extra["sigma_mv"]) if has_sigma_mv else 0.0

        if has_fsvr:
            fsvr_raw[i] = fsvr_val
        if has_sigma_mv:
            sigma_mv_raw[i] = sigma_mv_val

        vec = build_nonconformity_vector(
            iou=iou_val,
            solidity_sim=sol_val,
            ar_err=ar_val,
            edge_f1=edge_val,
            fsvr=fsvr_val,
            sigma_mv=sigma_mv_val,
            clip_unit_metrics=True,
        )
        z_6d[i] = vec
        z_4d[i] = vec[:4]
        measured_mask[i, :4] = True
        measured_mask[i, 4] = has_fsvr
        measured_mask[i, 5] = has_sigma_mv

    # Attach standardized CRC-PhysRoute feature columns to the DataFrame
    df_out["z_1_minus_iou"] = z_6d[:, 0]
    df_out["z_1_minus_solidity_sim"] = z_6d[:, 1]
    df_out["z_ar_err"] = z_6d[:, 2]
    df_out["z_1_minus_edge_f1"] = z_6d[:, 3]
    df_out["z_fsvr"] = z_6d[:, 4]
    df_out["z_sigma_mv"] = z_6d[:, 5]
    df_out["fsvr_measured"] = fsvr_raw
    df_out["sigma_mv_measured"] = sigma_mv_raw
    df_out["z_measured_count"] = measured_mask.sum(axis=1).astype(np.int64)

    object_df = build_object_clustered_dataframe(df_out, cluster_col=cluster_col)
    # Attach object-mean non-conformity features to the object-clustered DataFrame
    z_col_names = [
        "z_1_minus_iou",
        "z_1_minus_solidity_sim",
        "z_ar_err",
        "z_1_minus_edge_f1",
    ]
    z_obj_means = (
        df_out.groupby(cluster_col, sort=False)[z_col_names]
        .mean()
        .reset_index()
        .rename(columns={c: f"{c}_mean" for c in z_col_names})
    )
    object_df = object_df.merge(z_obj_means, on=cluster_col, how="left")

    return FYDP20CRCBundle(
        merged_df=df_out,
        object_clustered_df=object_df,
        cluster_col=cluster_col,
        n_objects=int(df_out[cluster_col].nunique()),
        n_targets=int(n_rows),
        target_ids=tuple(df_out["target_id"].astype(str).tolist()),
        objects=tuple(df_out[cluster_col].astype(str).tolist()),
        lenses=tuple(df_out["lens"].astype(str).tolist()),
        z_matrix_6d=z_6d,
        z_matrix_4d_measured=z_4d,
        measured_feature_mask=measured_mask,
        topo_ok=df_out["topo_ok"].to_numpy(dtype=bool),
        neus_v6_accepted=df_out["neus_v6_accepted"].to_numpy(dtype=bool),
        iou_source=iou_source,
    )


def _describe_numeric(series: pd.Series) -> dict[str, float]:
    """Compute exact summary statistics over finite observations only."""
    clean = series.dropna().to_numpy(dtype=np.float64)
    if clean.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": int(clean.size),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0,
        "min": float(np.min(clean)),
        "q25": float(np.quantile(clean, 0.25)),
        "median": float(np.median(clean)),
        "q75": float(np.quantile(clean, 0.75)),
        "max": float(np.max(clean)),
    }


def run_real_data_audit_summary(merged_df: pd.DataFrame) -> dict[str, Any]:
    """Run an immediate real-data audit summary with zero fabricated numbers."""
    n_targets = int(len(merged_df))
    n_objects = int(merged_df["object"].nunique())
    lenses = sorted(merged_df["lens"].unique().tolist())

    # 1. SHA-256 duplicate audit
    dup_rows = merged_df.loc[merged_df["exact_sha256_duplicates"] > 0]
    sha256_audit = {
        "total_photos_inspected": int(merged_df["photos_inspected"].sum()),
        "total_valid_unique_photos": int(merged_df["valid_unique_photos"].sum()),
        "total_exact_sha256_duplicates": int(merged_df["exact_sha256_duplicates"].sum()),
        "targets_with_duplicates_count": int(len(dup_rows)),
        "targets_with_duplicates": [
            {
                "target_id": str(r["target_id"]),
                "photos_inspected": int(r["photos_inspected"]),
                "valid_unique_photos": int(r["valid_unique_photos"]),
                "exact_sha256_duplicates": int(r["exact_sha256_duplicates"]),
                "duplicate_rate_pct": round(100.0 * float(r["sha256_duplicate_rate"]), 2),
            }
            for _, r in dup_rows.iterrows()
        ],
    }

    # 2. NeuS v6 4-gate accept vs reject breakdown
    acc_df = merged_df.loc[merged_df["neus_v6_accepted"]]
    rej_df = merged_df.loc[~merged_df["neus_v6_accepted"]]

    by_lens: dict[str, dict[str, int]] = {}
    for lens in lenses:
        sub = merged_df.loc[merged_df["lens"] == lens]
        by_lens[lens] = {
            "total": int(len(sub)),
            "accepted": int(sub["neus_v6_accepted"].sum()),
            "rejected": int((~sub["neus_v6_accepted"]).sum()),
        }

    gate_failure_counts = {
        "iou_below_0.72": int((~merged_df["neus_v6_gate_iou_pass"]).sum()),
        "solidity_sim_below_0.85": int((~merged_df["neus_v6_gate_solidity_pass"]).sum()),
        "aspect_ratio_err_above_0.22": int((~merged_df["neus_v6_gate_ar_pass"]).sum()),
        "edge_f1_below_0.65": int((~merged_df["neus_v6_gate_edge_f1_pass"]).sum()),
    }

    rejected_targets = [
        {
            "target_id": str(r["target_id"]),
            "object": str(r["object"]),
            "lens": str(r["lens"]),
            "production_match_iou": float(r["neus_v6_production_match_iou"]),
            "solidity_sim": float(r["neus_v6_solidity_sim"]),
            "aspect_ratio_err": float(r["neus_v6_aspect_ratio_err"]),
            "edge_f1": float(r["neus_v6_edge_f1"]),
            "n_gates_failed": int(r["neus_v6_n_gates_failed"]),
            "rejection_reasons": str(r["neus_v6_rejection_reasons"]),
        }
        for _, r in rej_df.iterrows()
    ]

    neus_v6_audit = {
        "accepted_count": int(len(acc_df)),
        "rejected_count": int(len(rej_df)),
        "accept_rate_pct": round(100.0 * len(acc_df) / n_targets, 2),
        "reject_rate_pct": round(100.0 * len(rej_df) / n_targets, 2),
        "by_lens": by_lens,
        "gate_thresholds": dict(NEUS_V6_GATE_THRESHOLDS),
        "gate_failure_counts": gate_failure_counts,
        "rejected_targets": rejected_targets,
        "accepted_metrics": {
            "production_match_iou": _describe_numeric(acc_df["neus_v6_production_match_iou"]),
            "solidity_sim": _describe_numeric(acc_df["neus_v6_solidity_sim"]),
            "aspect_ratio_err": _describe_numeric(acc_df["neus_v6_aspect_ratio_err"]),
            "edge_f1": _describe_numeric(acc_df["neus_v6_edge_f1"]),
        },
        "rejected_metrics": {
            "production_match_iou": _describe_numeric(rej_df["neus_v6_production_match_iou"]),
            "solidity_sim": _describe_numeric(rej_df["neus_v6_solidity_sim"]),
            "aspect_ratio_err": _describe_numeric(rej_df["neus_v6_aspect_ratio_err"]),
            "edge_f1": _describe_numeric(rej_df["neus_v6_edge_f1"]),
        },
    }

    # 3. V4 volume inflation ratios (strictly over measured physical_volume_ml rows)
    vol_measured = merged_df.loc[merged_df["has_physical_volume"]]
    vol_unmeasured = merged_df.loc[~merged_df["has_physical_volume"], "target_id"].tolist()

    mode_a_max_row = vol_measured.loc[vol_measured["mode_a_volume_ratio"].idxmax()]
    mode_a_min_row = vol_measured.loc[vol_measured["mode_a_volume_ratio"].idxmin()]
    mode_b_max_row = vol_measured.loc[
        vol_measured["mode_b_length_scaled_volume_ratio"].idxmax()
    ]
    mode_b_min_row = vol_measured.loc[
        vol_measured["mode_b_length_scaled_volume_ratio"].idxmin()
    ]

    volume_inflation_audit = {
        "n_targets_measured": int(len(vol_measured)),
        "n_objects_measured": int(vol_measured["object"].nunique()),
        "unmeasured_targets": vol_unmeasured,
        "mode_a_volume_ratio": _describe_numeric(vol_measured["mode_a_volume_ratio"]),
        "mode_a_volume_rel_error_pct": _describe_numeric(
            vol_measured["mode_a_volume_rel_error_pct"]
        ),
        "mode_b_length_scaled_volume_ratio": _describe_numeric(
            vol_measured["mode_b_length_scaled_volume_ratio"]
        ),
        "mode_a_extremes": {
            "max_target": str(mode_a_max_row["target_id"]),
            "max_ratio": float(mode_a_max_row["mode_a_volume_ratio"]),
            "min_target": str(mode_a_min_row["target_id"]),
            "min_ratio": float(mode_a_min_row["mode_a_volume_ratio"]),
        },
        "mode_b_extremes": {
            "max_target": str(mode_b_max_row["target_id"]),
            "max_ratio": float(mode_b_max_row["mode_b_length_scaled_volume_ratio"]),
            "min_target": str(mode_b_min_row["target_id"]),
            "min_ratio": float(mode_b_min_row["mode_b_length_scaled_volume_ratio"]),
        },
        "per_target_ratios": [
            {
                "target_id": str(r["target_id"]),
                "physical_volume_ml": float(r["physical_volume_ml"]),
                "mode_a_volume_ml": float(r["mode_a_unconstrained_volume_ml"]),
                "mode_a_ratio": float(r["mode_a_volume_ratio"]),
                "mode_b_volume_ml": float(r["mode_b_length_scaled_volume_ml"]),
                "mode_b_ratio": float(r["mode_b_length_scaled_volume_ratio"]),
            }
            for _, r in vol_measured.iterrows()
        ],
    }

    # 4. 1D balance-jig CoM audit (strictly over pen/highlighter/scissor)
    bal_df = merged_df.loc[merged_df["has_balance_jig_reading"]]
    balance_jig_audit = {
        "n_targets_measured": int(len(bal_df)),
        "n_objects_measured": int(bal_df["object"].nunique()),
        "measured_objects": sorted(bal_df["object"].unique().tolist()),
        "unmeasured_targets_count": int(n_targets - len(bal_df)),
        "com_abs_error_uniform_cm": _describe_numeric(bal_df["com_abs_error_uniform_cm"]),
        "per_target": [
            {
                "target_id": str(r["target_id"]),
                "object": str(r["object"]),
                "lens": str(r["lens"]),
                "uniform_com_axial_cm": float(r["uniform_com_axial_cm"]),
                "exp_balance_x_cm": float(r["exp_balance_x_cm"]),
                "com_abs_error_uniform_cm": float(r["com_abs_error_uniform_cm"]),
                "com_norm_error_uniform_pct": round(
                    float(r["com_norm_error_uniform_pct"]), 3
                ),
            }
            for _, r in bal_df.iterrows()
        ],
    }

    return {
        "dataset": {
            "n_targets": n_targets,
            "n_objects": n_objects,
            "lenses": lenses,
            "cluster_col": "object",
            "all_v4_watertight": bool(merged_df["v4_watertight"].all()),
            "all_neus_v6_watertight": bool(merged_df["neus_v6_watertight"].all()),
            "all_topo_ok": bool(merged_df["topo_ok"].all()),
            "geometry_validated_3d_scan_count": int(
                merged_df["geometry_validated_3d_scan"].sum()
            ),
        },
        "sha256_duplicate_audit": sha256_audit,
        "neus_v6_4gate_audit": neus_v6_audit,
        "v4_volume_inflation_audit": volume_inflation_audit,
        "balance_jig_com_audit": balance_jig_audit,
        "crc_feature_provenance": {
            "measured_features": list(MEASURED_4D_FEATURE_NAMES),
            "unmeasured_features_in_csv": ["FSVR", "sigma_mv"],
            "fabricated_numbers": 0,
        },
    }


def format_audit_summary_report(summary: Mapping[str, Any]) -> str:
    """Format the real-data audit summary dictionary into a concise readable report."""
    ds = summary["dataset"]
    sha = summary["sha256_duplicate_audit"]
    v6 = summary["neus_v6_4gate_audit"]
    vol = summary["v4_volume_inflation_audit"]
    bal = summary["balance_jig_com_audit"]

    lines = [
        "=== Track A FYDP-20 Real-Data Audit Summary (Zero Fabricated Numbers) ===",
        f"Targets: {ds['n_targets']} ({ds['n_objects']} independent objects x {ds['lenses']})",
        f"Watertight: v4={ds['all_v4_watertight']}, NeuS_v6={ds['all_neus_v6_watertight']}, "
        f"topo_ok={ds['all_topo_ok']}, 3D_scan_validated={ds['geometry_validated_3d_scan_count']}/{ds['n_targets']}",
        "",
        "[1] SHA-256 Duplicate Audit:",
        f"  Photos inspected: {sha['total_photos_inspected']} | "
        f"Valid unique: {sha['total_valid_unique_photos']} | "
        f"Exact SHA-256 duplicates: {sha['total_exact_sha256_duplicates']}",
    ]
    for d in sha["targets_with_duplicates"]:
        lines.append(
            f"  - {d['target_id']}: {d['photos_inspected']} inspected -> "
            f"{d['valid_unique_photos']} unique + {d['exact_sha256_duplicates']} exact duplicates "
            f"({d['duplicate_rate_pct']:.2f}%)"
        )

    lines.extend(
        [
            "",
            "[2] NeuS v6 4-Gate Production Audit:",
            f"  ACCEPTED: {v6['accepted_count']}/{ds['n_targets']} ({v6['accept_rate_pct']:.1f}%) | "
            f"REJECTED: {v6['rejected_count']}/{ds['n_targets']} ({v6['reject_rate_pct']:.1f}%)",
            f"  By lens: 1x={v6['by_lens']['1x']['accepted']}/{v6['by_lens']['1x']['total']} accepted, "
            f"2x={v6['by_lens']['2x']['accepted']}/{v6['by_lens']['2x']['total']} accepted",
            f"  Gate failures: IoU<0.72={v6['gate_failure_counts']['iou_below_0.72']}, "
            f"SoliditySim<0.85={v6['gate_failure_counts']['solidity_sim_below_0.85']}, "
            f"AR_Err>0.22={v6['gate_failure_counts']['aspect_ratio_err_above_0.22']}, "
            f"EdgeF1<0.65={v6['gate_failure_counts']['edge_f1_below_0.65']}",
            "  Rejected targets:",
        ]
    )
    for r in v6["rejected_targets"]:
        lines.append(
            f"    - {r['target_id']}: IoU={r['production_match_iou']:.4f}, "
            f"Sol={r['solidity_sim']:.4f}, AR_Err={r['aspect_ratio_err']:.4f}, "
            f"EdgeF1={r['edge_f1']:.4f} | {r['rejection_reasons']}"
        )

    ma = vol["mode_a_volume_ratio"]
    mb = vol["mode_b_length_scaled_volume_ratio"]
    lines.extend(
        [
            "",
            f"[3] V4 Volume Inflation Ratios (n={vol['n_targets_measured']} targets / "
            f"{vol['n_objects_measured']} objects; unmeasured={vol['unmeasured_targets']}):",
            f"  Mode A ratio (V_rec / V_phys): median={ma['median']:.4f}x, mean={ma['mean']:.4f}x, "
            f"IQR=[{ma['q25']:.4f}x, {ma['q75']:.4f}x], range=[{ma['min']:.4f}x ({vol['mode_a_extremes']['min_target']}), "
            f"{ma['max']:.4f}x ({vol['mode_a_extremes']['max_target']})]",
            f"  Mode B length-scaled ratio:    median={mb['median']:.4f}x, mean={mb['mean']:.4f}x, "
            f"IQR=[{mb['q25']:.4f}x, {mb['q75']:.4f}x], range=[{mb['min']:.4f}x ({vol['mode_b_extremes']['min_target']}), "
            f"{mb['max']:.4f}x ({vol['mode_b_extremes']['max_target']})]",
            "",
            f"[4] 1D Balance-Jig CoM Audit (n={bal['n_targets_measured']} targets / "
            f"{bal['n_objects_measured']} objects: {bal['measured_objects']}):",
            f"  |CoM_uniform - x_bal| (cm): median={bal['com_abs_error_uniform_cm']['median']:.3f}, "
            f"mean={bal['com_abs_error_uniform_cm']['mean']:.3f}, "
            f"range=[{bal['com_abs_error_uniform_cm']['min']:.3f}, {bal['com_abs_error_uniform_cm']['max']:.3f}]",
        ]
    )
    for b in bal["per_target"]:
        lines.append(
            f"    - {b['target_id']}: uniform={b['uniform_com_axial_cm']:.3f} cm, "
            f"balance={b['exp_balance_x_cm']:.3f} cm, abs_err={b['com_abs_error_uniform_cm']:.3f} cm "
            f"({b['com_norm_error_uniform_pct']:.2f}% of Mode B length)"
        )

    lines.extend(
        [
            "",
            "[5] CRC-PhysRoute Feature Provenance:",
            f"  Directly measured in CSVs (4/6): {summary['crc_feature_provenance']['measured_features']}",
            f"  Unmeasured in CSVs (2/6, zero-padded with mask=False): "
            f"{summary['crc_feature_provenance']['unmeasured_features_in_csv']}",
        ]
    )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load, validate, and audit Track A FYDP-20 real CSVs for CRC-PhysRoute."
    )
    parser.add_argument(
        "--v4-csv",
        type=Path,
        default=DEFAULT_V4_CSV_PATH,
        help="Path to p2_sota_v4_audited_metrics.csv",
    )
    parser.add_argument(
        "--neus-v6-csv",
        type=Path,
        default=DEFAULT_NEUS_V6_CSV_PATH,
        help="Path to p2_neus_v6_production_audit.csv",
    )
    parser.add_argument(
        "--iou-source",
        choices=("neus_v6", "v4_heldout_test"),
        default="neus_v6",
        help="IoU column used for CRC-PhysRoute 1-IoU coordinate.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save the real-data audit summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entry point for immediate real-data audit and CRC bundle verification."""
    args = _parse_args(argv)
    merged = load_and_merge_fydp20(args.v4_csv, args.neus_v6_csv, strict=True)
    bundle = to_crc_physroute_bundle(merged, iou_source=args.iou_source)
    summary = run_real_data_audit_summary(bundle.merged_df)
    print(format_audit_summary_report(summary))
    print(
        f"\nCRC-PhysRoute bundle ready: z_matrix_6d={bundle.z_matrix_6d.shape}, "
        f"z_matrix_4d_measured={bundle.z_matrix_4d_measured.shape}, "
        f"object_clustered_df={bundle.object_clustered_df.shape} "
        f"(cluster_col={bundle.cluster_col!r}, n_objects={bundle.n_objects})"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
