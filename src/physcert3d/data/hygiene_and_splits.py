"""Stage 0 data hygiene, zero-leakage view splitting, mask statistics, and pose gate.

This module implements the Stage 0 verification gates for PhysCert3D:
1. Content-based SHA-256 deduplication of raw view images with full audit trail.
2. Elevation-ring and azimuth-stratified train/val/test view splitting with strict
   zero-leakage assertions across indices, paths, IDs, and content hashes.
3. Train-only foreground mask statistics fitting with explicit val/test path
   leakage guards.
4. Circular azimuth permutation gate comparing true-label circular median and RMS
   error (under optimal global offset alignment) against an empirical null of
   random label permutations.

Only standard scientific Python packages (``numpy``, ``hashlib``, ``pandas``)
and the Python standard library are used.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PathLike = Union[str, os.PathLike[str]]

# Default candidate column names for auto-detection in stratified_view_split.
_ELEVATION_COL_CANDIDATES: Tuple[str, ...] = (
    "elevation_ring",
    "elev_ring",
    "ring",
    "elevation_deg",
    "elevation",
    "elev_deg",
    "elev",
)
_AZIMUTH_COL_CANDIDATES: Tuple[str, ...] = (
    "azimuth_deg",
    "azimuth",
    "azim_deg",
    "azim",
    "angle_deg",
    "theta_deg",
)
_LEAKAGE_ID_COL_CANDIDATES: Tuple[str, ...] = (
    "sha256",
    "file_hash",
    "content_hash",
    "image_path",
    "mask_path",
    "path",
    "filepath",
    "file_path",
    "filename",
    "view_id",
    "image_id",
    "sample_id",
    "id",
)

# Regex matching path segments or delimited filename tokens indicating val/test splits.
_FORBIDDEN_SPLIT_PATTERN = re.compile(
    r"(?:^|[/\\_\-.])(val|valid|validation|test|testing|holdout|eval)(?:$|[/\\_\-.0-9])",
    re.IGNORECASE,
)


class DataLeakageError(AssertionError):
    """Raised when a train/val/test data leakage invariant is violated."""


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_path_str(path: PathLike) -> str:
    """Return a normalized string representation of a filesystem path."""
    return os.path.normpath(os.fspath(path))


def deduplicate_by_sha256(
    image_paths: Iterable[PathLike],
    *,
    chunk_size: int = 65536,
    strict: bool = True,
) -> Tuple[list[str], dict[str, list[str]], dict[str, Any]]:
    """Deduplicate image files by exact SHA-256 content hash.

    Preserves input order so the first occurrence of any content hash is kept as
    the canonical file and subsequent byte-identical files are recorded as
    duplicates.

    Args:
        image_paths: Iterable of filesystem paths to image files.
        chunk_size: Streaming read buffer size in bytes (default 65,536).
        strict: If True (default), raise ``FileNotFoundError`` for missing files.
            If False, skip missing files and record them under
            ``audit["missing_files"]``.

    Returns:
        A 3-tuple ``(unique_paths, duplicate_map, audit)`` where:
            - ``unique_paths``: List of kept canonical file paths (as strings).
            - ``duplicate_map``: Mapping ``canonical_path -> [duplicate_paths]``
              for every canonical file that had one or more duplicates.
            - ``audit``: Structured audit dictionary with counts, hash maps,
              duplicate groups, and missing-file diagnostics.

    Raises:
        FileNotFoundError: If ``strict=True`` and any input path does not exist
            or is not a regular file.
        ValueError: If ``chunk_size <= 0``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    unique_paths: list[str] = []
    duplicate_map: dict[str, list[str]] = {}
    hash_to_canonical: dict[str, str] = {}
    sha256_by_path: dict[str, str] = {}
    duplicates_by_hash: dict[str, list[str]] = {}
    missing_files: list[str] = []
    total_input = 0

    for raw_path in image_paths:
        total_input += 1
        path_obj = Path(raw_path)
        path_str = os.fspath(raw_path)

        if not path_obj.is_file():
            if strict:
                raise FileNotFoundError(f"Image file not found: {path_str}")
            missing_files.append(path_str)
            continue

        digest = _sha256_file(path_obj, chunk_size=chunk_size)
        sha256_by_path[path_str] = digest

        if digest not in hash_to_canonical:
            hash_to_canonical[digest] = path_str
            unique_paths.append(path_str)
        else:
            canonical = hash_to_canonical[digest]
            duplicate_map.setdefault(canonical, []).append(path_str)
            duplicates_by_hash.setdefault(digest, [canonical]).append(path_str)

    n_duplicates = sum(len(dups) for dups in duplicate_map.values())
    n_existing = total_input - len(missing_files)

    audit: dict[str, Any] = {
        "total_input_files": total_input,
        "existing_files": n_existing,
        "missing_files": missing_files,
        "unique_files": len(unique_paths),
        "duplicate_files": n_duplicates,
        "duplicate_groups": len(duplicate_map),
        "duplicate_rate": (n_duplicates / n_existing) if n_existing > 0 else 0.0,
        "sha256_by_path": sha256_by_path,
        "duplicates_by_hash": duplicates_by_hash,
    }

    assert len(unique_paths) + n_duplicates == n_existing, (
        "Accounting mismatch between unique files, duplicates, and existing files."
    )
    return unique_paths, duplicate_map, audit


def _resolve_column(
    df: pd.DataFrame,
    explicit: Optional[str],
    candidates: Sequence[str],
    role: str,
) -> str:
    """Resolve a required DataFrame column by explicit name or candidate list."""
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(
                f"Specified {role} column '{explicit}' not found in DataFrame "
                f"columns: {list(df.columns)}"
            )
        return explicit

    lower_to_actual = {str(col).lower(): col for col in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_to_actual:
            return lower_to_actual[cand.lower()]

    raise KeyError(
        f"Could not infer {role} column from DataFrame columns {list(df.columns)}. "
        f"Expected one of {list(candidates)} or pass `{role}_col` explicitly."
    )


def _compute_elevation_strata(series: pd.Series, n_bins: int) -> pd.Series:
    """Convert elevation ring or angle values into discrete stratum labels."""
    if series.isna().any():
        raise ValueError("Elevation column contains NaN values.")

    # Discrete/categorical rings or small set of discrete elevation angles.
    n_unique = series.nunique(dropna=True)
    if (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_integer_dtype(series)
        or n_unique <= max(12, n_bins)
    ):
        return series.astype(str)

    # Continuous elevation values: quantile-bin into n_bins rings.
    effective_bins = min(n_bins, n_unique)
    binned = pd.qcut(series.astype(float), q=effective_bins, duplicates="drop")
    return binned.astype(str)


def _compute_azimuth_bins(series: pd.Series, n_bins: int) -> pd.Series:
    """Bin azimuth angles (in degrees, wrapped to [0, 360)) into equal sectors."""
    if series.isna().any():
        raise ValueError("Azimuth column contains NaN values.")

    angles = np.mod(series.astype(float).to_numpy(), 360.0)
    bin_width = 360.0 / float(n_bins)
    bin_idx = np.floor(angles / bin_width).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    return pd.Series(bin_idx, index=series.index, dtype=int)


def _allocate_stratum_counts(
    stratum_size: int,
    fracs: np.ndarray,
    remaining_targets: np.ndarray,
) -> np.ndarray:
    """Allocate integer (train, val, test) counts for a single stratum.

    Uses proportional quotas combined with global remaining-target tracking so
    rounding remainders stay globally balanced across all strata.
    """
    raw = stratum_size * fracs
    counts = np.floor(raw).astype(int)
    remainder = stratum_size - int(counts.sum())

    if remainder > 0:
        # Prioritize splits with the largest positive deficit relative to global target,
        # breaking ties by fractional quota remainder.
        frac_part = raw - counts
        for _ in range(remainder):
            deficits = remaining_targets - counts
            # Score: prioritize splits that still need samples globally, then fractional part.
            scores = np.where(deficits > 0, deficits + frac_part, frac_part - 1e6)
            winner = int(np.argmax(scores))
            counts[winner] += 1

    return counts


def _assert_zero_leakage(
    splits: Mapping[str, pd.DataFrame],
    original_df: pd.DataFrame,
    extra_id_cols: Sequence[str] = (),
) -> None:
    """Enforce strict zero-leakage invariants across train, val, and test splits."""
    names = ("train", "val", "test")
    frames = [splits[name] for name in names]

    # 1. Exact row count conservation.
    total_rows = sum(len(df) for df in frames)
    if total_rows != len(original_df):
        raise DataLeakageError(
            f"Split row count mismatch: sum={total_rows} != input={len(original_df)}."
        )

    # 2. Disjoint original DataFrame indices.
    idx_sets = {name: set(splits[name].index.tolist()) for name in names}
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            overlap = idx_sets[name_a] & idx_sets[name_b]
            if overlap:
                raise DataLeakageError(
                    f"Index leakage detected between '{name_a}' and '{name_b}': "
                    f"{len(overlap)} overlapping indices."
                )

    if set().union(*idx_sets.values()) != set(original_df.index.tolist()):
        raise DataLeakageError("Union of split indices does not match input DataFrame index.")

    # 3. Disjointness across all present identifier, path, and hash columns.
    check_cols = list(
        dict.fromkeys(
            [
                col
                for col in (*_LEAKAGE_ID_COL_CANDIDATES, *extra_id_cols)
                if col in original_df.columns
            ]
        )
    )
    for col in check_cols:
        val_sets: dict[str, set[Any]] = {}
        for name in names:
            series = splits[name][col].dropna()
            if "path" in col.lower() or "file" in col.lower():
                val_sets[name] = {_normalize_path_str(str(v)) for v in series}
            else:
                val_sets[name] = set(series.tolist())

        for i, name_a in enumerate(names):
            for name_b in names[i + 1 :]:
                overlap = val_sets[name_a] & val_sets[name_b]
                if overlap:
                    sample_items = list(overlap)[:5]
                    raise DataLeakageError(
                        f"Zero-leakage violation on column '{col}' between "
                        f"'{name_a}' and '{name_b}': {len(overlap)} shared values "
                        f"(examples: {sample_items})."
                    )


def stratified_view_split(
    views_df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
    *,
    elevation_col: Optional[str] = None,
    azimuth_col: Optional[str] = None,
    n_elevation_bins: int = 4,
    n_azimuth_bins: int = 4,
    id_cols: Sequence[str] = (),
) -> dict[str, pd.DataFrame]:
    """Split multi-view records into train/val/test stratified by elevation and azimuth.

    Views are grouped by ``(elevation_ring, azimuth_sector)`` strata so that
    train, validation, and test splits each receive balanced angular coverage
    around the object. Strict zero-leakage assertions verify disjoint indices,
    file paths, view IDs, and SHA-256 content hashes across all three splits.

    Args:
        views_df: DataFrame of deduplicated views containing elevation and
            azimuth columns.
        train_frac: Target fraction of views assigned to ``train`` (default 0.6).
        val_frac: Target fraction of views assigned to ``val`` (default 0.2).
            The remaining ``1.0 - train_frac - val_frac`` goes to ``test``.
        seed: Random seed for reproducible per-stratum shuffling.
        elevation_col: Optional explicit elevation column name. If None,
            auto-detected from standard names (e.g., ``elevation_ring``,
            ``elevation_deg``).
        azimuth_col: Optional explicit azimuth column name. If None,
            auto-detected from standard names (e.g., ``azimuth_deg``,
            ``azimuth``).
        n_elevation_bins: Number of quantile bins if elevation is continuous.
        n_azimuth_bins: Number of equal azimuth sectors across ``[0, 360)``.
        id_cols: Optional additional identifier columns to enforce zero overlap.

    Returns:
        Dictionary ``{"train": train_df, "val": val_df, "test": test_df}`` where
        each DataFrame is a copy preserving original indices and adding a
        ``"split"`` column.

    Raises:
        ValueError: If fractions are invalid or ``views_df`` is empty or has
            non-unique indices.
        DataLeakageError: If any zero-leakage invariant fails (e.g., duplicate
            paths or SHA-256 hashes straddling splits).
    """
    if not isinstance(views_df, pd.DataFrame):
        raise TypeError(f"views_df must be a pandas DataFrame, got {type(views_df).__name__}")
    if len(views_df) == 0:
        raise ValueError("views_df must not be empty.")
    if not views_df.index.is_unique:
        raise ValueError("views_df must have a unique index before splitting.")

    test_frac = 1.0 - float(train_frac) - float(val_frac)
    if not (0.0 < train_frac < 1.0) or not (0.0 <= val_frac < 1.0) or test_frac <= 0.0:
        raise ValueError(
            f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}, "
            f"implied test_frac={test_frac:.6f}. Require train_frac > 0, val_frac >= 0, "
            f"and train_frac + val_frac < 1."
        )
    if n_elevation_bins <= 0 or n_azimuth_bins <= 0:
        raise ValueError("n_elevation_bins and n_azimuth_bins must be positive integers.")

    elev_name = _resolve_column(views_df, elevation_col, _ELEVATION_COL_CANDIDATES, "elevation")
    azim_name = _resolve_column(views_df, azimuth_col, _AZIMUTH_COL_CANDIDATES, "azimuth")

    elev_strata = _compute_elevation_strata(views_df[elev_name], n_elevation_bins)
    azim_bins = _compute_azimuth_bins(views_df[azim_name], n_azimuth_bins)
    stratum_key = elev_strata + "__az" + azim_bins.astype(str)

    rng = np.random.default_rng(seed)
    fracs = np.array([train_frac, val_frac, test_frac], dtype=float)
    n_total = len(views_df)

    # Global exact integer targets using largest-remainder rounding.
    raw_global = n_total * fracs
    global_targets = np.floor(raw_global).astype(int)
    rem_global = n_total - int(global_targets.sum())
    if rem_global > 0:
        order = np.argsort(-(raw_global - global_targets))
        for idx in order[:rem_global]:
            global_targets[idx] += 1

    remaining_targets = global_targets.astype(float).copy()

    train_indices: list[Any] = []
    val_indices: list[Any] = []
    test_indices: list[Any] = []

    # Sort strata deterministically for reproducibility, processing larger strata first
    # so small strata absorb remaining global deficits cleanly.
    grouped = views_df.groupby(stratum_key, sort=True)
    strata_items = sorted(
        [(key, grp.index.to_numpy()) for key, grp in grouped],
        key=lambda item: (-len(item[1]), item[0]),
    )

    for _, idx_arr in strata_items:
        shuffled = idx_arr[rng.permutation(len(idx_arr))]
        counts = _allocate_stratum_counts(len(shuffled), fracs, remaining_targets)
        n_tr, n_va, n_te = int(counts[0]), int(counts[1]), int(counts[2])
        assert n_tr + n_va + n_te == len(shuffled)

        train_indices.extend(shuffled[:n_tr].tolist())
        val_indices.extend(shuffled[n_tr : n_tr + n_va].tolist())
        test_indices.extend(shuffled[n_tr + n_va :].tolist())
        remaining_targets -= counts

    splits: dict[str, pd.DataFrame] = {}
    for split_name, indices in (
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ):
        sub_df = views_df.loc[indices].copy()
        sub_df["split"] = split_name
        splits[split_name] = sub_df

    _assert_zero_leakage(splits, views_df, extra_id_cols=id_cols)
    return splits


def _check_mask_path_leakage(
    train_paths: Sequence[str],
    forbidden_paths: Optional[Iterable[PathLike]] = None,
) -> None:
    """Verify that no validation or test mask paths appear in training inputs."""
    normalized_train = [_normalize_path_str(p) for p in train_paths]

    # 1. Check path naming for explicit val/test split tokens.
    suspicious = [p for p in normalized_train if _FORBIDDEN_SPLIT_PATTERN.search(p)]
    if suspicious:
        raise DataLeakageError(
            f"Validation/test path leakage detected in train_masks: {suspicious[:5]}"
        )

    # 2. Check against explicitly supplied val/test forbidden paths if provided.
    if forbidden_paths is not None:
        forbidden_norm = {_normalize_path_str(p) for p in forbidden_paths}
        forbidden_names = {Path(p).name for p in forbidden_norm}
        direct_overlap = set(normalized_train) & forbidden_norm
        if direct_overlap:
            raise DataLeakageError(
                f"Forbidden val/test mask paths found in train_masks: "
                f"{sorted(direct_overlap)[:5]}"
            )
        # Also verify resolved canonical paths when files exist on disk.
        resolved_forbidden = {
            str(Path(p).resolve()) for p in forbidden_norm if Path(p).exists()
        }
        if resolved_forbidden:
            resolved_train = {
                str(Path(p).resolve()) for p in normalized_train if Path(p).exists()
            }
            resolved_overlap = resolved_train & resolved_forbidden
            if resolved_overlap:
                raise DataLeakageError(
                    f"Resolved val/test mask paths leaked into train_masks: "
                    f"{sorted(resolved_overlap)[:5]}"
                )
        # Guard against identical basenames if full paths differ only by prefix/symlink.
        train_names = {Path(p).name for p in normalized_train}
        if forbidden_names and (train_names & forbidden_names) and not resolved_forbidden:
            # Only flag basename collision when paths are not on disk and share exact
            # non-generic names that also match forbidden paths.
            overlap_names = sorted(train_names & forbidden_names)
            raise DataLeakageError(
                f"Basename collision between train_masks and forbidden val/test paths: "
                f"{overlap_names[:5]}"
            )


def _load_mask_array(path: PathLike) -> np.ndarray:
    """Load a 2D foreground mask from a .npy or .npz file using NumPy."""
    path_obj = Path(path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Mask file not found: {path_obj}")

    suffix = path_obj.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path_obj, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path_obj, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f"Empty .npz archive: {path_obj}")
            arr = archive[archive.files[0]]
    else:
        raise ValueError(
            f"Unsupported mask file extension '{suffix}' for '{path_obj}'. "
            "Supported formats using standard NumPy are '.npy' and '.npz'; "
            "for image formats, pass pre-loaded (path, mask_array) pairs or a mapping."
        )
    return np.asarray(arr)


def _extract_mask_records(
    train_masks: Any,
    mask_paths: Optional[Sequence[PathLike]],
) -> Tuple[list[np.ndarray], list[str]]:
    """Normalize supported train_masks inputs into (arrays, paths) lists."""
    arrays: list[np.ndarray] = []
    paths: list[str] = []

    if isinstance(train_masks, pd.DataFrame):
        if "split" in train_masks.columns:
            bad_splits = set(train_masks["split"].astype(str).str.lower().unique()) - {"train"}
            if bad_splits:
                raise DataLeakageError(
                    f"Non-train splits found in train_masks DataFrame: {sorted(bad_splits)}"
                )
        path_col = next(
            (c for c in ("mask_path", "image_path", "path", "filepath") if c in train_masks.columns),
            None,
        )
        if path_col is not None:
            paths = [os.fspath(p) for p in train_masks[path_col].tolist()]
        if "mask" in train_masks.columns:
            arrays = [np.asarray(m) for m in train_masks["mask"].tolist()]
        elif path_col is not None:
            arrays = [_load_mask_array(p) for p in paths]
        else:
            raise KeyError("DataFrame input must contain a 'mask' or 'mask_path' column.")
        return arrays, paths

    if isinstance(train_masks, Mapping):
        for k, v in train_masks.items():
            paths.append(os.fspath(k))
            arrays.append(np.asarray(v))
        return arrays, paths

    if isinstance(train_masks, np.ndarray):
        if train_masks.ndim == 2:
            arrays = [train_masks]
        elif train_masks.ndim == 3:
            arrays = [train_masks[i] for i in range(train_masks.shape[0])]
        else:
            raise ValueError(
                f"Expected 2D or 3D mask ndarray, got shape {train_masks.shape}."
            )
        if mask_paths is not None:
            paths = [os.fspath(p) for p in mask_paths]
        return arrays, paths

    items = list(train_masks)
    if not items:
        return [], []

    first = items[0]
    if isinstance(first, (str, os.PathLike)):
        paths = [os.fspath(p) for p in items]
        arrays = [_load_mask_array(p) for p in paths]
    elif isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], (str, os.PathLike)):
        for p, arr in items:
            paths.append(os.fspath(p))
            arrays.append(np.asarray(arr))
    else:
        arrays = [np.asarray(m) for m in items]
        if mask_paths is not None:
            paths = [os.fspath(p) for p in mask_paths]

    return arrays, paths


def fit_train_only_mask_stats(
    train_masks: Any,
    *,
    forbidden_paths: Optional[Iterable[PathLike]] = None,
    mask_paths: Optional[Sequence[PathLike]] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Fit foreground mask summary statistics strictly on training masks.

    Verifies that no validation or test paths leak into the training mask set
    before computing foreground area, coverage fraction, normalized centroid,
    and bounding-box statistics.

    Args:
        train_masks: Training masks provided in any of the following forms:
            - Sequence of ``.npy``/``.npz`` file paths.
            - Mapping ``{mask_path: mask_array}``.
            - Sequence of ``(mask_path, mask_array)`` tuples.
            - ``pd.DataFrame`` with ``mask`` and/or ``mask_path`` (and optional
              ``split`` column verified to be exclusively ``"train"``).
            - Sequence of 2D ``np.ndarray`` or a 3D ``(N, H, W)`` array (with
              optional ``mask_paths`` for path verification).
        forbidden_paths: Optional iterable of val/test paths that must not
            intersect with the training mask paths.
        mask_paths: Optional sequence of paths corresponding to array-only
            ``train_masks`` inputs.
        threshold: Binarization threshold applied to non-boolean masks
            (default 0.5; pixels strictly greater than ``threshold`` are
            foreground).

    Returns:
        Dictionary of train-only mask statistics and leakage verification
        metadata.

    Raises:
        DataLeakageError: If any val/test path or non-train split label leaks
            into ``train_masks``.
        ValueError: If ``train_masks`` is empty or any mask is not 2D.
    """
    if mask_paths is not None:
        _check_mask_path_leakage([os.fspath(p) for p in mask_paths], forbidden_paths)

    arrays, paths = _extract_mask_records(train_masks, mask_paths)
    if not arrays:
        raise ValueError("train_masks must contain at least one mask.")

    if paths:
        if len(paths) != len(arrays):
            raise ValueError(
                f"Length mismatch: {len(paths)} mask paths vs {len(arrays)} mask arrays."
            )
        _check_mask_path_leakage(paths, forbidden_paths)

    fg_fractions: list[float] = []
    areas_px: list[int] = []
    centroids_y: list[float] = []
    centroids_x: list[float] = []
    bbox_h_fracs: list[float] = []
    bbox_w_fracs: list[float] = []
    bbox_aspects: list[float] = []
    empty_count = 0

    for idx, raw_mask in enumerate(arrays):
        mask = np.asarray(raw_mask)
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        if mask.ndim != 2:
            raise ValueError(
                f"Mask at index {idx} must be 2D, got shape {mask.shape}."
            )

        h, w = mask.shape
        if h == 0 or w == 0:
            raise ValueError(f"Mask at index {idx} has zero spatial dimension: {mask.shape}.")

        if mask.dtype == np.bool_:
            binary = mask
        else:
            binary = mask.astype(float) > threshold

        area = int(binary.sum())
        areas_px.append(area)
        fg_fractions.append(area / float(h * w))

        if area == 0:
            empty_count += 1
            continue

        ys, xs = np.nonzero(binary)
        centroids_y.append(float(ys.mean()) / float(h))
        centroids_x.append(float(xs.mean()) / float(w))

        bbox_h = int(ys.max() - ys.min() + 1)
        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_h_fracs.append(bbox_h / float(h))
        bbox_w_fracs.append(bbox_w / float(w))
        bbox_aspects.append(bbox_w / float(bbox_h))

    fg_arr = np.asarray(fg_fractions, dtype=float)
    area_arr = np.asarray(areas_px, dtype=float)
    q_levels = (0.05, 0.25, 0.50, 0.75, 0.95)
    area_qs = np.quantile(area_arr, q_levels)
    fg_qs = np.quantile(fg_arr, q_levels)

    stats: dict[str, Any] = {
        "n_masks": len(arrays),
        "empty_mask_count": empty_count,
        "foreground_fraction_mean": float(fg_arr.mean()),
        "foreground_fraction_std": float(fg_arr.std(ddof=0)),
        "foreground_fraction_min": float(fg_arr.min()),
        "foreground_fraction_max": float(fg_arr.max()),
        "foreground_fraction_median": float(np.median(fg_arr)),
        "foreground_fraction_quantiles": {
            f"q{int(q * 100):02d}": float(v) for q, v in zip(q_levels, fg_qs)
        },
        "area_px_mean": float(area_arr.mean()),
        "area_px_std": float(area_arr.std(ddof=0)),
        "area_px_quantiles": {
            f"q{int(q * 100):02d}": float(v) for q, v in zip(q_levels, area_qs)
        },
        "centroid_y_mean": float(np.mean(centroids_y)) if centroids_y else float("nan"),
        "centroid_y_std": float(np.std(centroids_y, ddof=0)) if centroids_y else float("nan"),
        "centroid_x_mean": float(np.mean(centroids_x)) if centroids_x else float("nan"),
        "centroid_x_std": float(np.std(centroids_x, ddof=0)) if centroids_x else float("nan"),
        "bbox_height_frac_mean": float(np.mean(bbox_h_fracs)) if bbox_h_fracs else float("nan"),
        "bbox_width_frac_mean": float(np.mean(bbox_w_fracs)) if bbox_w_fracs else float("nan"),
        "bbox_aspect_ratio_mean": float(np.mean(bbox_aspects)) if bbox_aspects else float("nan"),
        "leakage_verified": True,
        "verified_train_paths": paths,
    }
    return stats


def _wrap_deg_signed(diff_deg: np.ndarray) -> np.ndarray:
    """Wrap angle differences in degrees to the symmetric interval [-180, 180)."""
    return np.mod(diff_deg + 180.0, 360.0) - 180.0


def _optimal_offset_metrics_batch(
    raw_diffs_deg: np.ndarray,
    coarse_grid_deg: np.ndarray,
    fine_offsets_deg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find optimal global circular offset and compute median & RMS errors.

    For each row of ``raw_diffs_deg`` (shape ``(B, N)``, representing
    ``landmark_angles - angles``), searches for the global constant offset
    ``delta in [0, 360)`` minimizing circular median absolute error via a
    two-stage coarse-to-fine grid search, and also evaluates the exact circular
    mean offset for RMS error. To ensure the permutation test is strictly fair,
    both the true labeling and every random permutation run through this exact
    same optimizer.

    Args:
        raw_diffs_deg: Array of shape ``(B, N)`` of pairwise angle differences
            in degrees.
        coarse_grid_deg: 1D array of coarse candidate offsets in ``[0, 360)``.
        fine_offsets_deg: 1D array of local refinement offsets centered at 0.

    Returns:
        Tuple ``(opt_offsets_deg, median_errors_deg, rms_errors_deg)``, each of
        shape ``(B,)``.
    """
    # Coarse search: shape (B, G, N)
    coarse_residuals = np.abs(
        _wrap_deg_signed(raw_diffs_deg[:, None, :] - coarse_grid_deg[None, :, None])
    )
    coarse_medians = np.median(coarse_residuals, axis=2)  # (B, G)
    best_coarse_idx = np.argmin(coarse_medians, axis=1)  # (B,)
    best_coarse_delta = coarse_grid_deg[best_coarse_idx]  # (B,)

    # Fine local refinement around best coarse offset: shape (B, F, N)
    fine_candidates = np.mod(best_coarse_delta[:, None] + fine_offsets_deg[None, :], 360.0)
    fine_residuals = np.abs(
        _wrap_deg_signed(raw_diffs_deg[:, None, :] - fine_candidates[:, :, None])
    )
    fine_medians = np.median(fine_residuals, axis=2)  # (B, F)
    best_fine_idx = np.argmin(fine_medians, axis=1)  # (B,)

    batch_idx = np.arange(raw_diffs_deg.shape[0])
    opt_offset_median = fine_candidates[batch_idx, best_fine_idx]
    best_median_err = fine_medians[batch_idx, best_fine_idx]

    # RMS error: evaluate at both the circular mean offset and the median-optimal
    # offset, taking the lower RMS so the RMS statistic is also offset-optimal.
    rad = np.deg2rad(raw_diffs_deg)
    circ_mean_offset = np.mod(
        np.rad2deg(np.arctan2(np.sin(rad).sum(axis=1), np.cos(rad).sum(axis=1))),
        360.0,
    )
    res_at_mean = _wrap_deg_signed(raw_diffs_deg - circ_mean_offset[:, None])
    rms_at_mean = np.sqrt(np.mean(res_at_mean ** 2, axis=1))

    res_at_med = _wrap_deg_signed(raw_diffs_deg - opt_offset_median[:, None])
    rms_at_med = np.sqrt(np.mean(res_at_med ** 2, axis=1))
    best_rms_err = np.minimum(rms_at_mean, rms_at_med)

    return opt_offset_median, best_median_err, best_rms_err


def azimuth_permutation_gate(
    angles_deg: Sequence[float] | np.ndarray,
    landmark_angles_deg: Sequence[float] | np.ndarray,
    n_perm: int = 2000,
    alpha: float = 0.01,
    seed: int = 42,
    *,
    allow_sign_flip: bool = False,
    coarse_step_deg: float = 5.0,
    fine_step_deg: float = 0.25,
    batch_size: int = 250,
) -> dict[str, Any]:
    """Run the Stage 0 circular azimuth permutation gate.

    Tests whether predicted/recorded view azimuths ``angles_deg`` exhibit
    statistically significant circular alignment with ground-truth physical
    landmark azimuths ``landmark_angles_deg`` after optimal constant offset
    alignment. Compares the true-label circular median and RMS errors against
    an empirical null distribution formed by ``n_perm`` random label
    permutations, where every permutation receives the exact same optimal
    offset search.

    Uses the conservative Phipson–Smyth Monte Carlo p-value:
    ``p = (1 + #{null <= observed}) / (n_perm + 1)``.

    Args:
        angles_deg: 1D array-like of camera/view azimuth angles in degrees.
        landmark_angles_deg: 1D array-like of paired landmark azimuth angles in
            degrees (same length as ``angles_deg``).
        n_perm: Number of random label permutations (default 2,000).
        alpha: Significance threshold for the PASS/FAIL gate (default 0.01).
        seed: Random seed for reproducible permutation sampling.
        allow_sign_flip: If True, also search over opposite rotation chirality
            (``-angles_deg``) for both true labels and permutations.
        coarse_step_deg: Coarse offset grid spacing in degrees (default 5.0).
        fine_step_deg: Fine refinement grid spacing in degrees (default 0.25).
        batch_size: Number of permutations processed per vectorized batch.

    Returns:
        Dictionary containing:
            - ``verdict``: ``"PASS"`` if both median and RMS permutation
              p-values are strictly less than ``alpha``, else ``"FAIL"``.
            - ``p_value``: Primary gate p-value (``max(p_value_median, p_value_rms)``).
            - ``p_value_median``: Exact Monte Carlo p-value for circular median error.
            - ``p_value_rms``: Exact Monte Carlo p-value for circular RMS error.
            - ``true_median_error_deg``: Observed optimal-offset circular median error.
            - ``true_rms_error_deg``: Observed optimal-offset circular RMS error.
            - ``optimal_offset_deg``: Optimal global azimuth offset in ``[0, 360)``.
            - ``optimal_sign``: ``+1`` (or ``-1`` if ``allow_sign_flip=True`` selected
              reversed chirality).
            - ``null_quantiles``: Nested dict of empirical null quantiles
              (``q01``, ``q05``, ``q10``, ``q50``, ``q90``, ``q95``) for both
              ``median_deg`` and ``rms_deg``.
            - ``n_samples``, ``n_perm``, ``alpha``, ``seed``: Audit parameters.

    Raises:
        ValueError: If inputs have mismatched lengths, fewer than 3 samples,
            non-finite values, or invalid ``n_perm`` / ``alpha``.
    """
    angles = np.asarray(angles_deg, dtype=float).ravel()
    landmarks = np.asarray(landmark_angles_deg, dtype=float).ravel()

    if angles.shape != landmarks.shape:
        raise ValueError(
            f"angles_deg and landmark_angles_deg must have the same length, "
            f"got {angles.shape[0]} vs {landmarks.shape[0]}."
        )
    n_samples = int(angles.shape[0])
    if n_samples < 3:
        raise ValueError(
            f"At least 3 paired azimuth observations are required, got {n_samples}."
        )
    if not (np.all(np.isfinite(angles)) and np.all(np.isfinite(landmarks))):
        raise ValueError("angles_deg and landmark_angles_deg must contain only finite values.")
    if n_perm <= 0:
        raise ValueError(f"n_perm must be positive, got {n_perm}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if coarse_step_deg <= 0 or fine_step_deg <= 0:
        raise ValueError("coarse_step_deg and fine_step_deg must be positive.")

    angles = np.mod(angles, 360.0)
    landmarks = np.mod(landmarks, 360.0)

    coarse_grid = np.arange(0.0, 360.0, coarse_step_deg, dtype=float)
    fine_offsets = np.arange(
        -coarse_step_deg, coarse_step_deg + fine_step_deg * 0.5, fine_step_deg, dtype=float
    )

    def _eval_batch(lm_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        diffs_pos = lm_batch - angles[None, :]
        off_pos, med_pos, rms_pos = _optimal_offset_metrics_batch(
            diffs_pos, coarse_grid, fine_offsets
        )
        signs = np.ones(lm_batch.shape[0], dtype=int)
        if not allow_sign_flip:
            return off_pos, med_pos, rms_pos, signs

        diffs_neg = lm_batch + angles[None, :]
        off_neg, med_neg, rms_neg = _optimal_offset_metrics_batch(
            diffs_neg, coarse_grid, fine_offsets
        )
        use_neg = med_neg < med_pos
        opt_off = np.where(use_neg, off_neg, off_pos)
        best_med = np.where(use_neg, med_neg, med_pos)
        best_rms = np.minimum(rms_pos, rms_neg)
        signs = np.where(use_neg, -1, 1)
        return opt_off, best_med, best_rms, signs

    # 1. Observed true-label metrics.
    obs_off, obs_med, obs_rms, obs_sign = _eval_batch(landmarks[None, :])
    true_offset = float(obs_off[0])
    true_median = float(obs_med[0])
    true_rms = float(obs_rms[0])
    true_sign = int(obs_sign[0])

    # 2. Empirical null distribution over n_perm random label permutations.
    rng = np.random.default_rng(seed)
    null_medians = np.empty(n_perm, dtype=float)
    null_rmss = np.empty(n_perm, dtype=float)

    start = 0
    while start < n_perm:
        end = min(start + batch_size, n_perm)
        bs = end - start
        # Generate independent random permutations of landmarks for this batch.
        perm_landmarks = np.empty((bs, n_samples), dtype=float)
        for i in range(bs):
            perm_landmarks[i] = landmarks[rng.permutation(n_samples)]
        _, batch_med, batch_rms, _ = _eval_batch(perm_landmarks)
        null_medians[start:end] = batch_med
        null_rmss[start:end] = batch_rms
        start = end

    # 3. Exact conservative Monte Carlo p-values (Phipson & Smyth, 2010).
    p_value_median = float((1 + np.sum(null_medians <= true_median)) / (n_perm + 1))
    p_value_rms = float((1 + np.sum(null_rmss <= true_rms)) / (n_perm + 1))
    p_value = max(p_value_median, p_value_rms)

    q_levels = (0.01, 0.05, 0.10, 0.50, 0.90, 0.95)
    med_qs = np.quantile(null_medians, q_levels)
    rms_qs = np.quantile(null_rmss, q_levels)

    null_quantiles: dict[str, dict[str, float]] = {
        "median_deg": {f"q{int(q * 100):02d}": float(v) for q, v in zip(q_levels, med_qs)},
        "rms_deg": {f"q{int(q * 100):02d}": float(v) for q, v in zip(q_levels, rms_qs)},
    }

    verdict = "PASS" if (p_value_median < alpha and p_value_rms < alpha) else "FAIL"

    return {
        "verdict": verdict,
        "p_value": p_value,
        "p_value_median": p_value_median,
        "p_value_rms": p_value_rms,
        "true_median_error_deg": true_median,
        "true_rms_error_deg": true_rms,
        "optimal_offset_deg": true_offset,
        "optimal_sign": true_sign,
        "null_quantiles": null_quantiles,
        "null_median_mean_deg": float(null_medians.mean()),
        "null_rms_mean_deg": float(null_rmss.mean()),
        "n_samples": n_samples,
        "n_perm": n_perm,
        "alpha": alpha,
        "seed": seed,
    }


__all__ = [
    "DataLeakageError",
    "deduplicate_by_sha256",
    "stratified_view_split",
    "fit_train_only_mask_stats",
    "azimuth_permutation_gate",
]
