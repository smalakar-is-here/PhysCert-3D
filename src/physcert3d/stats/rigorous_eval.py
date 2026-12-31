"""Statistical Rigor & Evaluation Engine for PhysCert-3D (CRC-PhysRoute).

Implements the pre-registered Section 5 statistical protocol using pure
NumPy, SciPy, and pandas:

1. ``aggregate_seed_means``: Per-object/condition seed aggregation to eliminate
   pseudoreplication across multi-seed runs.
2. ``mann_whitney_and_stratified_perm``: Two-sample Mann-Whitney U test,
   Van Elteren (1960) stratified rank-sum test when ``strata`` is supplied, and
   exact stratum-restricted (e.g., paradigm-blocked) permutation test (supporting
   both mean-difference and stratified rank-sum test statistics).
3. ``paired_wilcoxon_contrast``: Strictly paired Wilcoxon signed-rank test
   with matched-pairs rank-biserial effect size and Hodges-Lehmann estimator
   for within-object contrasts (e.g., CRC-PhysRoute vs. Always-Mode-A/B1),
   reporting both ``n_pairs`` and ``n_nonzero``.
4. ``delong_auroc_ci`` & ``object_block_bootstrap_ci``: Fast exact DeLong
   AUROC variance/CI/z-test (Sun & Xu, 2014) for 1-row-per-object tables,
   automatic cluster-aware block bootstrap dispatch when ``cluster_ids`` has
   multi-row clusters (e.g., FYDP-20 n=10 objects with paired 1x/2x lenses or
   pooled Track B paradigms), and small-cluster BCa safety warnings.
5. ``spearman_equivalence_upper_bound``: Unfolded/signed TOST bootstrap
   equivalence test (default) and optional folded ``|rho_s|`` bound for
   ``|rho_s| < thresh`` (SC4 / RQ4 scalar-mass insufficiency), with optional
   cluster-aware block resampling via ``cluster_ids``.
6. ``apply_multiplicity_control``: Unified family-wise Holm-Bonferroni
   (FWER <= 0.05) with explicit confirmatory endpoint-family validation for
   confirmatory hypotheses (H1--H5) and Benjamini-Hochberg FDR (q <= 0.05)
   for exploratory ablations (A1--A6).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "aggregate_seed_means",
    "mann_whitney_and_stratified_perm",
    "paired_wilcoxon_contrast",
    "delong_auroc_ci",
    "object_block_bootstrap_ci",
    "spearman_equivalence_upper_bound",
    "apply_multiplicity_control",
]

_DEFAULT_SEED_COL_NAMES = frozenset({"seed", "random_seed", "seed_id", "seed_idx"})


# ---------------------------------------------------------------------------
# 1. Seed-level aggregation (anti-pseudoreplication)
# ---------------------------------------------------------------------------


def aggregate_seed_means(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str] | None = None,
    seed_col: str | None = None,
    include_seed_count: bool = False,
) -> pd.DataFrame:
    """Aggregate multi-seed runs to per-unit means to prevent pseudoreplication.

    Parameters
    ----------
    df : pd.DataFrame
        Input evaluation table containing repeated random-seed runs.
    group_cols : Sequence[str]
        Columns defining the independent experimental unit (e.g.,
        ``["object_id", "paradigm"]`` or ``["object_id", "lens", "paradigm"]``).
    metric_cols : Sequence[str] or None, optional
        Numeric metric columns to average. If ``None``, all numeric columns not
        in ``group_cols`` and not matching a seed identifier column are averaged.
    seed_col : str or None, optional
        Explicit seed column name to exclude from averaging (and count if
        ``include_seed_count=True``). If ``None``, standard names
        (``seed``, ``random_seed``, ``seed_id``, ``seed_idx``) are excluded.
    include_seed_count : bool, default False
        If ``True``, appends an ``n_seeds`` column recording how many rows were
        collapsed into each aggregated unit.

    Returns
    -------
    pd.DataFrame
        Aggregated DataFrame with exactly one row per unique ``group_cols``
        combination and arithmetic means across seeds for all metric columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    group_cols_list = list(group_cols)
    if not group_cols_list:
        raise ValueError("group_cols must contain at least one column name.")

    missing_groups = [c for c in group_cols_list if c not in df.columns]
    if missing_groups:
        raise KeyError(f"group_cols not found in DataFrame: {missing_groups}")

    excluded = set(group_cols_list)
    if seed_col is not None:
        excluded.add(seed_col)
    else:
        excluded.update(
            c for c in df.columns if c.lower() in _DEFAULT_SEED_COL_NAMES
        )

    if metric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_metrics = [c for c in numeric_cols if c not in excluded]
    else:
        target_metrics = list(metric_cols)
        missing_metrics = [c for c in target_metrics if c not in df.columns]
        if missing_metrics:
            raise KeyError(f"metric_cols not found in DataFrame: {missing_metrics}")

    if df.empty:
        out_cols = group_cols_list + target_metrics
        if include_seed_count:
            out_cols.append("n_seeds")
        return pd.DataFrame(columns=out_cols)

    grouped = df.groupby(group_cols_list, dropna=False, sort=False, as_index=False)

    if target_metrics:
        agg_df = grouped[target_metrics].mean(numeric_only=True)
    else:
        agg_df = df[group_cols_list].drop_duplicates().reset_index(drop=True)

    if include_seed_count:
        counts = (
            df.groupby(group_cols_list, dropna=False, sort=False)
            .size()
            .reset_index(name="n_seeds")
        )
        agg_df = agg_df.merge(counts, on=group_cols_list, how="left")

    return agg_df


# ---------------------------------------------------------------------------
# 2. Unpaired Accepted vs. Rejected: Van Elteren / MWU + Stratified Permutation
# ---------------------------------------------------------------------------


def _parse_strata(
    strata: Any,
    n_acc: int,
    n_rej: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize strata into (accepted_strata, rejected_strata) arrays."""
    if strata is None:
        return None
    if isinstance(strata, tuple) and len(strata) == 2:
        s_a = np.asarray(strata[0])
        s_r = np.asarray(strata[1])
        if s_a.ndim != 1 or s_r.ndim != 1:
            raise ValueError("Tuple strata entries must be 1D arrays.")
        if len(s_a) != n_acc or len(s_r) != n_rej:
            raise ValueError(
                f"Strata tuple lengths ({len(s_a)}, {len(s_r)}) must match "
                f"(len(accepted_vals)={n_acc}, len(rejected_vals)={n_rej})."
            )
        return s_a, s_r

    s_all = np.asarray(strata)
    if s_all.ndim != 1 or len(s_all) != n_acc + n_rej:
        raise ValueError(
            f"1D strata length ({len(s_all)}) must equal "
            f"len(accepted_vals) + len(rejected_vals) ({n_acc + n_rej})."
        )
    return s_all[:n_acc], s_all[n_acc:]


def _van_elteren_stratified_rank_sum(
    strata_blocks: list[tuple[np.ndarray, np.ndarray]],
    alternative: str,
) -> dict[str, Any]:
    """Compute the exact Van Elteren (1960) stratified Mann-Whitney / rank-sum test.

    Each element of ``strata_blocks`` is ``(block_vals, block_is_acc)`` for one
    stratum h. Uses standard locally most powerful weights w_h = 1 / (N_h + 1)
    and exact tie-corrected within-stratum variance.
    """
    num = 0.0
    var_sum = 0.0
    weighted_u = 0.0
    weighted_pairs = 0.0
    n_informative = 0

    for block_vals, is_acc in strata_blocks:
        n1 = int(np.sum(is_acc))
        n_tot = len(block_vals)
        n2 = n_tot - n1
        if n1 == 0 or n2 == 0:
            continue

        n_informative += 1
        ranks = stats.rankdata(block_vals, method="average")
        w_acc = float(np.sum(ranks[is_acc]))
        u_h = w_acc - 0.5 * n1 * (n1 + 1)
        e_u = 0.5 * n1 * n2

        # Tie correction for within-stratum Mann-Whitney U variance
        _, tie_counts = np.unique(block_vals, return_counts=True)
        tie_term = float(np.sum(tie_counts**3 - tie_counts))
        denom_tie = float(n_tot * (n_tot - 1))
        var_u = (n1 * n2 / 12.0) * (
            (n_tot + 1.0) - (tie_term / denom_tie if denom_tie > 0.0 else 0.0)
        )
        var_u = max(0.0, var_u)

        weight_h = 1.0 / float(n_tot + 1)
        num += weight_h * (u_h - e_u)
        var_sum += (weight_h**2) * var_u
        weighted_u += weight_h * u_h
        weighted_pairs += weight_h * (n1 * n2)

    if n_informative == 0 or weighted_pairs <= 0.0:
        return {
            "van_elteren_z": float("nan"),
            "van_elteren_p": 1.0,
            "stratified_cles": float("nan"),
            "stratified_rank_biserial_r": float("nan"),
            "n_informative_strata": 0,
            "weighted_u_centered": 0.0,
        }

    strat_cles = float(weighted_u / weighted_pairs)
    strat_rb = float(2.0 * strat_cles - 1.0)

    if var_sum > 0.0:
        z_stat = float(num / np.sqrt(var_sum))
        if alternative == "two-sided":
            p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
        elif alternative == "less":
            p_val = float(stats.norm.cdf(z_stat))
        else:
            p_val = float(stats.norm.sf(z_stat))
    else:
        if np.isclose(num, 0.0):
            z_stat = 0.0
            p_val = 1.0 if alternative == "two-sided" else 0.5
        elif num < 0.0:
            z_stat = float(-np.inf)
            p_val = 0.0 if alternative in {"two-sided", "less"} else 1.0
        else:
            z_stat = float(np.inf)
            p_val = 0.0 if alternative in {"two-sided", "greater"} else 1.0

    return {
        "van_elteren_z": z_stat,
        "van_elteren_p": p_val,
        "stratified_cles": strat_cles,
        "stratified_rank_biserial_r": strat_rb,
        "n_informative_strata": n_informative,
        "weighted_u_centered": float(num),
    }


def mann_whitney_and_stratified_perm(
    accepted_vals: Sequence[float] | np.ndarray,
    rejected_vals: Sequence[float] | np.ndarray,
    strata: Any = None,
    n_perm: int = 10000,
    seed: int = 42,
    alternative: str = "two-sided",
    *,
    perm_stat: str = "mean_diff",
) -> dict[str, Any]:
    """Compare unpaired accepted vs. rejected groups via stratified rank-sum
    (Van Elteren), Mann-Whitney U, and exact (optionally stratified) permutation testing.

    When ``strata`` is provided (e.g., reconstruction paradigm), computes both the
    exact Van Elteren (1960) stratified rank-sum test (``van_elteren_z``,
    ``van_elteren_p``, ``stratified_cles``, ``stratified_rank_biserial_r``) and
    a stratum-restricted permutation test so paradigm confounding / Simpson's
    paradox is eliminated. Unstratified pooled Mann-Whitney U (``mwu_u``, ``mwu_p``)
    is still returned for diagnostic comparison with ``mwu_is_unstratified=True``.

    Parameters
    ----------
    accepted_vals : array-like of float
        Per-object metric values in the certified/accepted group.
    rejected_vals : array-like of float
        Per-object metric values in the rejected group.
    strata : array-like or tuple of two array-likes or None, optional
        Blocking factor (e.g., reconstruction paradigm). May be passed either as
        a single 1D array of length ``len(accepted_vals) + len(rejected_vals)``
        (concatenated accepted then rejected) or as a 2-tuple
        ``(accepted_strata, rejected_strata)``. When provided, group labels are
        permuted strictly within each stratum preserving stratum-level counts.
    n_perm : int, default 10000
        Number of Monte Carlo permutations.
    seed : int, default 42
        Random seed for reproducible permutation draws.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        Alternative hypothesis for ``accepted`` relative to ``rejected``
        (e.g., ``'less'`` tests whether accepted error < rejected error).
    perm_stat : {'mean_diff', 'van_elteren', 'rank_sum'}, default 'mean_diff'
        Test statistic used in the permutation test. ``'mean_diff'`` permutes the
        difference in group means; ``'van_elteren'`` / ``'rank_sum'`` permutes the
        stratified Van Elteren weighted rank-sum statistic.

    Returns
    -------
    dict[str, Any]
        Dictionary containing Mann-Whitney U, Van Elteren stratified rank-sum
        statistics (when ``strata`` is supplied), ``primary_rank_p``, effect sizes,
        observed mean/median differences, stratified permutation p-value, and sample sizes.
    """
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            f"alternative must be 'two-sided', 'less', or 'greater'; got {alternative!r}"
        )
    if perm_stat not in {"mean_diff", "van_elteren", "rank_sum"}:
        raise ValueError(
            f"perm_stat must be 'mean_diff', 'van_elteren', or 'rank_sum'; got {perm_stat!r}"
        )
    if n_perm < 1:
        raise ValueError("n_perm must be a positive integer.")

    acc_raw = np.asarray(accepted_vals, dtype=np.float64).ravel()
    rej_raw = np.asarray(rejected_vals, dtype=np.float64).ravel()

    parsed_strata = _parse_strata(strata, len(acc_raw), len(rej_raw))

    acc_mask = np.isfinite(acc_raw)
    rej_mask = np.isfinite(rej_raw)
    acc = acc_raw[acc_mask]
    rej = rej_raw[rej_mask]

    n_acc = len(acc)
    n_rej = len(rej)
    if n_acc == 0 or n_rej == 0:
        raise ValueError(
            f"Both accepted ({n_acc}) and rejected ({n_rej}) groups must be non-empty "
            "after removing non-finite values."
        )

    # Pooled Mann-Whitney U test (unstratified when strata is provided)
    mwu_res = stats.mannwhitneyu(acc, rej, alternative=alternative, method="auto")
    u_stat = float(mwu_res.statistic)
    mwu_p = float(mwu_res.pvalue)
    cles = u_stat / (n_acc * n_rej)
    # Signed rank-biserial correlation in [-1, 1]: negative => accepted < rejected
    rank_biserial_r = 2.0 * cles - 1.0

    # Observed differences
    obs_mean_diff = float(np.mean(acc) - np.mean(rej))
    obs_median_diff = float(np.median(acc) - np.median(rej))

    # Build strata blocks for Van Elteren and stratified permutation
    rng = np.random.default_rng(seed)
    all_vals = np.concatenate([acc, rej])
    is_acc_all = np.concatenate(
        [np.ones(n_acc, dtype=bool), np.zeros(n_rej, dtype=bool)]
    )
    total_sum = float(np.sum(all_vals))

    if parsed_strata is None:
        strata_blocks_full = [(all_vals, is_acc_all)]
        n_strata = 1
        stratified = False
        ve_res: dict[str, Any] = {
            "van_elteren_z": None,
            "van_elteren_p": None,
            "stratified_cles": float(cles),
            "stratified_rank_biserial_r": float(rank_biserial_r),
            "n_informative_strata": 1,
            "weighted_u_centered": None,
        }
    else:
        s_acc = parsed_strata[0][acc_mask]
        s_rej = parsed_strata[1][rej_mask]
        s_all = np.concatenate([s_acc, s_rej])
        unique_strata = pd.unique(s_all)
        strata_blocks_full = []
        for st in unique_strata:
            st_mask = s_all == st
            strata_blocks_full.append((all_vals[st_mask], is_acc_all[st_mask]))
        n_strata = len(strata_blocks_full)
        stratified = True
        ve_res = _van_elteren_stratified_rank_sum(strata_blocks_full, alternative=alternative)

    chunk_size = 2000
    use_rank_perm = perm_stat in {"van_elteren", "rank_sum"}

    if not use_rank_perm:
        perm_acc_sums = np.zeros(n_perm, dtype=np.float64)
        for block_vals, block_is_acc in strata_blocks_full:
            k_acc = int(np.sum(block_is_acc))
            m_block = len(block_vals)
            if k_acc == 0:
                continue
            if k_acc == m_block:
                perm_acc_sums += float(np.sum(block_vals))
                continue

            for start in range(0, n_perm, chunk_size):
                end = min(start + chunk_size, n_perm)
                c = end - start
                keys = rng.random((c, m_block))
                if k_acc <= m_block - k_acc:
                    idx = np.argpartition(keys, kth=k_acc - 1, axis=1)[:, :k_acc]
                    perm_acc_sums[start:end] += block_vals[idx].sum(axis=1)
                else:
                    k_rej = m_block - k_acc
                    idx_rej = np.argpartition(keys, kth=k_rej - 1, axis=1)[:, :k_rej]
                    perm_acc_sums[start:end] += float(np.sum(block_vals)) - block_vals[
                        idx_rej
                    ].sum(axis=1)

        perm_stats = perm_acc_sums / n_acc - (total_sum - perm_acc_sums) / n_rej
        obs_stat = obs_mean_diff
    else:
        # Stratified permutation on Van Elteren weighted centered U statistic:
        # sum_h w_h * (W_h - n1_h*(n1_h+1)/2 - n1_h*n2_h/2), w_h = 1 / (N_h + 1)
        perm_stats = np.zeros(n_perm, dtype=np.float64)
        obs_stat = 0.0
        for block_vals, block_is_acc in strata_blocks_full:
            k_acc = int(np.sum(block_is_acc))
            m_block = len(block_vals)
            k_rej = m_block - k_acc
            if k_acc == 0 or k_rej == 0:
                continue

            ranks = stats.rankdata(block_vals, method="average")
            weight_h = 1.0 / float(m_block + 1)
            shift_h = 0.5 * k_acc * (k_acc + 1) + 0.5 * k_acc * k_rej
            obs_stat += weight_h * (float(np.sum(ranks[block_is_acc])) - shift_h)

            total_rank_sum = float(np.sum(ranks))
            for start in range(0, n_perm, chunk_size):
                end = min(start + chunk_size, n_perm)
                c = end - start
                keys = rng.random((c, m_block))
                if k_acc <= k_rej:
                    idx = np.argpartition(keys, kth=k_acc - 1, axis=1)[:, :k_acc]
                    w_perm = ranks[idx].sum(axis=1)
                else:
                    idx_rej = np.argpartition(keys, kth=k_rej - 1, axis=1)[:, :k_rej]
                    w_perm = total_rank_sum - ranks[idx_rej].sum(axis=1)
                perm_stats[start:end] += weight_h * (w_perm - shift_h)

    tol = 1e-12
    if alternative == "two-sided":
        extreme_count = int(np.sum(np.abs(perm_stats) >= abs(obs_stat) - tol))
    elif alternative == "less":
        extreme_count = int(np.sum(perm_stats <= obs_stat + tol))
    else:  # greater
        extreme_count = int(np.sum(perm_stats >= obs_stat - tol))

    # Phipson-Smyth (2010) exact finite-sample permutation p-value
    perm_p = float((extreme_count + 1) / (n_perm + 1))

    primary_rank_p = (
        float(ve_res["van_elteren_p"])
        if stratified and ve_res["van_elteren_p"] is not None
        else mwu_p
    )

    return {
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "accepted_mean": float(np.mean(acc)),
        "rejected_mean": float(np.mean(rej)),
        "accepted_median": float(np.median(acc)),
        "rejected_median": float(np.median(rej)),
        "obs_mean_diff": obs_mean_diff,
        "obs_median_diff": obs_median_diff,
        "mwu_u": u_stat,
        "mwu_p": mwu_p,
        "mwu_is_unstratified": stratified,
        "van_elteren_z": ve_res["van_elteren_z"],
        "van_elteren_p": ve_res["van_elteren_p"],
        "primary_rank_p": primary_rank_p,
        "cles": float(cles),
        "rank_biserial_r": float(rank_biserial_r),
        "stratified_cles": ve_res["stratified_cles"],
        "stratified_rank_biserial_r": ve_res["stratified_rank_biserial_r"],
        "perm_p": perm_p,
        "perm_stat": perm_stat,
        "n_perm": int(n_perm),
        "stratified": stratified,
        "n_strata": n_strata,
        "n_informative_strata": int(ve_res["n_informative_strata"]),
        "alternative": alternative,
    }


# ---------------------------------------------------------------------------
# 3. Within-Object Paired Wilcoxon Signed-Rank Contrast
# ---------------------------------------------------------------------------


def paired_wilcoxon_contrast(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    alternative: str = "less",
) -> dict[str, Any]:
    """Perform a strictly paired Wilcoxon signed-rank contrast on identical objects.

    Parameters
    ----------
    x : array-like of float
        Measurements for method A (e.g., ``CRC-PhysRoute`` error per object).
    y : array-like of float
        Paired measurements for method B (e.g., ``Always-Mode-A`` or
        ``Always-Mode-B1`` error on the exact same objects in the same order).
    alternative : {'less', 'greater', 'two-sided'}, default 'less'
        Alternative hypothesis on ``x - y``. Default ``'less'`` tests whether
        ``x`` achieves lower error than ``y`` (RQ3 / H3).

    Returns
    -------
    dict[str, Any]
        Dictionary containing Wilcoxon statistic, p-value, paired difference
        summaries, Hodges-Lehmann pseudomedian, matched-pairs rank-biserial
        correlation ``rank_biserial_r``, and both ``n_pairs`` and ``n_nonzero``.
    """
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            f"alternative must be 'two-sided', 'less', or 'greater'; got {alternative!r}"
        )

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()

    if len(x_arr) != len(y_arr):
        raise ValueError(
            f"Paired Wilcoxon contrast requires equal-length arrays; "
            f"got len(x)={len(x_arr)} and len(y)={len(y_arr)}."
        )

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_clean = x_arr[valid]
    y_clean = y_arr[valid]
    n_pairs = len(x_clean)

    if n_pairs == 0:
        raise ValueError("No valid finite pairs available for Wilcoxon contrast.")

    diff = x_clean - y_clean
    nz_mask = diff != 0.0
    diff_nz = diff[nz_mask]
    n_nonzero = len(diff_nz)

    # Hodges-Lehmann pseudomedian of paired differences
    if n_pairs <= 2000:
        iu = np.triu_indices(n_pairs)
        walsh_avgs = 0.5 * (diff[iu[0]] + diff[iu[1]])
        hl_diff = float(np.median(walsh_avgs))
    else:
        hl_diff = float(np.median(diff))

    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "alternative": alternative,
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "hodges_lehmann_diff": 0.0,
            "rank_biserial_r": 0.0,
            "w_plus": 0.0,
            "w_minus": 0.0,
        }

    ranks = stats.rankdata(np.abs(diff_nz))
    w_plus = float(np.sum(ranks[diff_nz > 0.0]))
    w_minus = float(np.sum(ranks[diff_nz < 0.0]))
    total_rank_sum = w_plus + w_minus
    rank_biserial_r = float((w_plus - w_minus) / total_rank_sum)

    res = stats.wilcoxon(
        diff_nz,
        alternative=alternative,
        zero_method="wilcox",
        method="auto",
    )

    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "alternative": alternative,
        "n_pairs": n_pairs,
        "n_nonzero": n_nonzero,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "hodges_lehmann_diff": hl_diff,
        "rank_biserial_r": rank_biserial_r,
        "w_plus": w_plus,
        "w_minus": w_minus,
    }


# ---------------------------------------------------------------------------
# 4. DeLong AUROC CI & Object-Clustered Block Bootstrap CI
# ---------------------------------------------------------------------------


def _fast_auroc_point_estimate(yt: np.ndarray, ys: np.ndarray) -> float:
    """Fast O(N log N) exact midrank AUROC point estimate."""
    pos_scores = ys[yt == 1]
    neg_scores = ys[yt == 0]
    m = len(pos_scores)
    n = len(neg_scores)
    if m == 0 or n == 0:
        raise ValueError("AUROC requires both positive and negative samples.")
    tx = stats.rankdata(pos_scores, method="average")
    tz = stats.rankdata(np.concatenate([pos_scores, neg_scores]), method="average")
    return float(np.mean((tz[:m] - tx) / n))


def delong_auroc_ci(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    null_auroc: float = 0.50,
    *,
    cluster_ids: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    boot_method: str = "percentile",
) -> dict[str, Any]:
    """Compute exact AUROC, variance/SE, confidence interval, and z-test.

    For independent 1-row-per-object data (``cluster_ids=None`` or 1 row per
    cluster), uses the O(N log N) fast DeLong algorithm (Sun & Xu, 2014; IEEE
    Signal Processing Letters) via midranks, matching DeLong, DeLong &
    Clarke-Pearson (1988) identically with proper tie handling.

    When ``cluster_ids`` is provided and contains multi-row clusters (e.g.,
    Track A FYDP-20 n=10 paired-lens objects or pooled Track B paradigms),
    naive i.i.d. DeLong underestimates SE; this function automatically switches
    to cluster-level block bootstrap (``object_block_bootstrap_ci`` with
    ``method=boot_method``, defaulting to ``'percentile'``).

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Binary ground-truth labels (e.g., failure indicator = 1, pass = 0).
    y_score : array-like of float
        Continuous risk/non-conformity scores (higher => more likely positive).
    alpha : float, default 0.05
        Significance level for the two-sided ``(1 - alpha)`` confidence interval.
    null_auroc : float, default 0.50
        Null hypothesis AUROC value for the z-test (e.g., 0.50 or 0.80).
    cluster_ids : array-like or None, optional
        Optional cluster/object identifiers. If any cluster has >1 row, uses
        object-level block bootstrap instead of i.i.d. DeLong.
    n_boot : int, default 10000
        Number of cluster bootstrap resamples when ``cluster_ids`` is clustered.
    seed : int, default 42
        Random seed for cluster bootstrap reproducibility.
    boot_method : {'percentile', 'bca'}, default 'percentile'
        Bootstrap interval method when ``cluster_ids`` is clustered.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``auroc``, ``se``, ``variance``, ``ci_low``, ``ci_high``,
        ``z_stat``, ``p_value_two_sided``, ``p_value_greater``, ``n_pos``,
        ``n_neg``, ``clustered``, ``n_clusters``, and ``ci_method``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")

    yt_raw = np.asarray(y_true).ravel()
    ys_raw = np.asarray(y_score, dtype=np.float64).ravel()

    if len(yt_raw) != len(ys_raw):
        raise ValueError(
            f"y_true (len={len(yt_raw)}) and y_score (len={len(ys_raw)}) must have equal length."
        )

    if cluster_ids is not None:
        cid_raw = np.asarray(cluster_ids).ravel()
        if len(cid_raw) != len(yt_raw):
            raise ValueError(
                f"cluster_ids (len={len(cid_raw)}) must match y_true (len={len(yt_raw)})."
            )
    else:
        cid_raw = None

    valid = np.isfinite(ys_raw) & pd.notna(yt_raw)
    yt = yt_raw[valid].astype(int)
    ys = ys_raw[valid]
    cid = cid_raw[valid] if cid_raw is not None else None

    unique_labels = set(np.unique(yt).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"y_true must be binary {{0, 1}}; got values {unique_labels}")

    pos_scores = ys[yt == 1]
    neg_scores = ys[yt == 0]
    m = len(pos_scores)
    n = len(neg_scores)

    if m == 0 or n == 0:
        raise ValueError(
            f"DeLong AUROC requires both positive (m={m}) and negative (n={n}) samples."
        )

    # Dispatch to cluster-aware block bootstrap if multi-row clusters are present
    if cid is not None:
        n_unique_clusters = int(pd.unique(cid).size)
        if n_unique_clusters < len(yt):
            boot_df = pd.DataFrame(
                {"cluster": cid, "y_true": yt, "y_score": ys}
            )
            boot_res = object_block_bootstrap_ci(
                df=boot_df,
                cluster_col="cluster",
                metric_fn=lambda sub: _fast_auroc_point_estimate(
                    sub["y_true"].to_numpy(), sub["y_score"].to_numpy()
                ),
                n_boot=n_boot,
                alpha=alpha,
                seed=seed,
                method=boot_method,
            )
            auroc = float(boot_res["estimate"])
            se = float(boot_res["se"])
            variance = float(se**2)
            ci_low = float(np.clip(boot_res["ci_low"], 0.0, 1.0))
            ci_high = float(np.clip(boot_res["ci_high"], 0.0, 1.0))

            if se > 0.0:
                z_stat = float((auroc - null_auroc) / se)
                p_two_sided = float(2.0 * stats.norm.sf(abs(z_stat)))
                p_greater = float(stats.norm.sf(z_stat))
            else:
                if np.isclose(auroc, null_auroc):
                    z_stat = 0.0
                    p_two_sided = 1.0
                    p_greater = 0.5
                elif auroc > null_auroc:
                    z_stat = float(np.inf)
                    p_two_sided = 0.0
                    p_greater = 0.0
                else:
                    z_stat = float(-np.inf)
                    p_two_sided = 0.0
                    p_greater = 1.0

            return {
                "auroc": auroc,
                "se": se,
                "variance": variance,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "alpha": float(alpha),
                "null_auroc": float(null_auroc),
                "z_stat": z_stat,
                "p_value_two_sided": p_two_sided,
                "p_value_greater": p_greater,
                "n_pos": m,
                "n_neg": n,
                "clustered": True,
                "n_clusters": n_unique_clusters,
                "ci_method": f"cluster_block_bootstrap_{boot_method}",
            }

    # Sun & Xu (2014) fast DeLong via midranks (i.i.d. 1-row-per-object case)
    tx = stats.rankdata(pos_scores, method="average")
    ty = stats.rankdata(neg_scores, method="average")
    tz = stats.rankdata(np.concatenate([pos_scores, neg_scores]), method="average")

    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m

    auroc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    variance = s10 / m + s01 / n
    se = float(np.sqrt(max(variance, 0.0)))

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = float(np.clip(auroc - z_crit * se, 0.0, 1.0))
    ci_high = float(np.clip(auroc + z_crit * se, 0.0, 1.0))

    if se > 0.0:
        z_stat = float((auroc - null_auroc) / se)
        p_two_sided = float(2.0 * stats.norm.sf(abs(z_stat)))
        p_greater = float(stats.norm.sf(z_stat))
    else:
        if np.isclose(auroc, null_auroc):
            z_stat = 0.0
            p_two_sided = 1.0
            p_greater = 0.5
        elif auroc > null_auroc:
            z_stat = float(np.inf)
            p_two_sided = 0.0
            p_greater = 0.0
        else:
            z_stat = float(-np.inf)
            p_two_sided = 0.0
            p_greater = 1.0

    return {
        "auroc": auroc,
        "se": se,
        "variance": float(variance),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": float(alpha),
        "null_auroc": float(null_auroc),
        "z_stat": z_stat,
        "p_value_two_sided": p_two_sided,
        "p_value_greater": p_greater,
        "n_pos": m,
        "n_neg": n,
        "clustered": False,
        "n_clusters": int(len(yt)),
        "ci_method": "delong",
    }


def object_block_bootstrap_ci(
    df: pd.DataFrame,
    cluster_col: str,
    metric_fn: Callable[[pd.DataFrame], float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    method: str = "percentile",
) -> dict[str, Any]:
    """Compute cluster/object-level block bootstrap confidence intervals.

    Designed for clustered captures such as FYDP-20 (``n=10`` independent
    objects, each with paired ``1x`` and ``2x`` lens captures): whole object
    clusters are resampled with replacement so within-object correlation is
    strictly preserved.

    Parameters
    ----------
    df : pd.DataFrame
        Evaluation table containing one or more rows per cluster/object.
    cluster_col : str
        Column identifying the independent cluster unit (e.g., ``"object_id"``).
    metric_fn : Callable[[pd.DataFrame], float]
        Function mapping a DataFrame (subset/resampled rows) to a scalar float.
    n_boot : int, default 10000
        Number of cluster bootstrap resamples.
    alpha : float, default 0.05
        Significance level for two-sided ``(1 - alpha)`` CI.
    seed : int, default 42
        Random seed for reproducible cluster resampling.
    method : {'percentile', 'bca'}, default 'percentile'
        Bootstrap interval construction method. ``'bca'`` applies
        bias-corrected and accelerated intervals via cluster-level jackknife
        (emits a UserWarning when ``n_clusters <= 10`` where percentile is preferred).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``estimate``, ``ci_low``, ``ci_high``, ``se``,
        ``n_clusters``, ``n_boot``, ``n_valid``, ``n_failed``, and ``method``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if cluster_col not in df.columns:
        raise KeyError(f"cluster_col {cluster_col!r} not found in DataFrame.")
    if n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    if method not in {"percentile", "bca"}:
        raise ValueError(f"method must be 'percentile' or 'bca'; got {method!r}")

    df_reset = df.reset_index(drop=True)
    cluster_groups = df_reset.groupby(cluster_col, sort=False).indices
    cluster_indices = [np.asarray(idxs, dtype=np.int64) for idxs in cluster_groups.values()]
    n_clusters = len(cluster_indices)

    if n_clusters < 2:
        raise ValueError(
            f"Block bootstrap requires at least 2 clusters; found {n_clusters}."
        )

    if method == "bca" and n_clusters <= 10:
        warnings.warn(
            f"BCa block bootstrap is unstable for small cluster counts (n_clusters={n_clusters} <= 10); "
            "consider using method='percentile'.",
            UserWarning,
            stacklevel=2,
        )

    point_estimate = float(metric_fn(df_reset))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    boot_vals.fill(np.nan)

    # Pre-draw all cluster index matrices for reproducibility
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))

    for b in range(n_boot):
        row_idx = np.concatenate([cluster_indices[c] for c in draws[b]])
        boot_df = df_reset.iloc[row_idx]
        try:
            val = float(metric_fn(boot_df))
            if np.isfinite(val):
                boot_vals[b] = val
        except (ValueError, ZeroDivisionError):
            continue

    valid_vals = boot_vals[np.isfinite(boot_vals)]
    n_valid = len(valid_vals)
    n_failed = n_boot - n_valid

    if n_valid == 0:
        raise ValueError(
            "All block bootstrap replicates failed or returned non-finite values."
        )

    se = float(np.std(valid_vals, ddof=1)) if n_valid > 1 else 0.0

    if method == "percentile":
        ci_low = float(np.quantile(valid_vals, alpha / 2.0))
        ci_high = float(np.quantile(valid_vals, 1.0 - alpha / 2.0))
    else:
        # Bias-corrected and accelerated (BCa) using cluster-level jackknife
        prop_less = np.mean(valid_vals < point_estimate)
        prop_less = float(np.clip(prop_less, 1.0 / (n_valid + 1), n_valid / (n_valid + 1)))
        z0 = float(stats.norm.ppf(prop_less))

        jack_vals = []
        for leave_out in range(n_clusters):
            keep_idx = np.concatenate(
                [cluster_indices[c] for c in range(n_clusters) if c != leave_out]
            )
            try:
                jv = float(metric_fn(df_reset.iloc[keep_idx]))
                if np.isfinite(jv):
                    jack_vals.append(jv)
            except (ValueError, ZeroDivisionError):
                continue

        if len(jack_vals) >= 2:
            jack_arr = np.asarray(jack_vals, dtype=np.float64)
            jack_mean = np.mean(jack_arr)
            diffs = jack_mean - jack_arr
            denom = 6.0 * (np.sum(diffs**2) ** 1.5)
            acc_param = float(np.sum(diffs**3) / denom) if denom > 0.0 else 0.0
        else:
            acc_param = 0.0

        z_lo = float(stats.norm.ppf(alpha / 2.0))
        z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

        def _bca_quantile(z_alpha: float) -> float:
            denom_adj = 1.0 - acc_param * (z0 + z_alpha)
            if denom_adj == 0.0:
                return 0.5
            adj_z = z0 + (z0 + z_alpha) / denom_adj
            return float(np.clip(stats.norm.cdf(adj_z), 0.0, 1.0))

        q_lo = _bca_quantile(z_lo)
        q_hi = _bca_quantile(z_hi)
        ci_low = float(np.quantile(valid_vals, q_lo))
        ci_high = float(np.quantile(valid_vals, q_hi))

    return {
        "estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "alpha": float(alpha),
        "n_clusters": n_clusters,
        "n_boot": int(n_boot),
        "n_valid": n_valid,
        "n_failed": n_failed,
        "method": method,
    }


# ---------------------------------------------------------------------------
# 5. SC4 / RQ4: Spearman Equivalence Bootstrap Test (TOST + Clustered)
# ---------------------------------------------------------------------------


def _rowwise_spearman(x_mat: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
    """Compute Spearman rank correlation row-by-row for 2D arrays (B, N)."""
    rx = stats.rankdata(x_mat, axis=1)
    ry = stats.rankdata(y_mat, axis=1)
    rx_c = rx - rx.mean(axis=1, keepdims=True)
    ry_c = ry - ry.mean(axis=1, keepdims=True)
    num = np.sum(rx_c * ry_c, axis=1)
    denom = np.sqrt(np.sum(rx_c**2, axis=1) * np.sum(ry_c**2, axis=1))
    out = np.full(x_mat.shape[0], np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = num[valid] / denom[valid]
    return np.clip(out, -1.0, 1.0)


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Fast 1D Spearman rank correlation returning NaN if constant."""
    if x.size < 2:
        return float("nan")
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2)))
    if denom <= 0.0:
        return float("nan")
    return float(np.clip(np.sum(rx_c * ry_c) / denom, -1.0, 1.0))


def spearman_equivalence_upper_bound(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    thresh: float = 0.50,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    *,
    cluster_ids: Sequence[Any] | np.ndarray | None = None,
    method: str = "tost",
) -> dict[str, Any]:
    """Bootstrap equivalence test for weak Spearman correlation |rho_s| < thresh.

    Tests ``H0: |rho_s| >= thresh`` vs. ``H1: |rho_s| < thresh`` (SC4 / RQ4:
    demonstrating that scalar mass APE is weakly correlated with normalized
    3D CoM / inertia error).

    By default (``method='tost'``), uses standard **Two One-Sided Tests (TOST)**
    on the unfolded/signed bootstrap distribution of ``rho_s`` (testing
    ``quantile(rho_s*, alpha) > -thresh`` AND ``quantile(rho_s*, 1 - alpha) < thresh``,
    equivalent to a ``(1 - 2*alpha)`` two-sided CI inside ``(-thresh, +thresh)``),
    avoiding the upward bias near 0 of folded ``|rho_s*|`` percentiles. When
    ``cluster_ids`` is provided, resamples whole object clusters with replacement
    to preserve within-object dependence.

    Parameters
    ----------
    x : array-like of float
        First variable (e.g., scalar mass APE per object).
    y : array-like of float
        Second variable (e.g., normalized 3D CoM error per object).
    thresh : float, default 0.50
        Equivalence ceiling on ``|rho_s|`` in ``(0, 1]``.
    n_boot : int, default 10000
        Number of bootstrap resamples.
    alpha : float, default 0.05
        One-sided significance level (0.05 => 90% TOST CI inside ``(-thresh, +thresh)``).
    seed : int, default 42
        Random seed for reproducible bootstrap draws.
    cluster_ids : array-like or None, optional
        Optional cluster/object identifiers for cluster-aware block bootstrap.
    method : {'tost', 'folded'}, default 'tost'
        Equivalence bound method. ``'tost'`` uses unfolded signed TOST bounds
        (recommended); ``'folded'`` uses the legacy one-sided quantile of ``|rho_s*|``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing observed ``rho``, ``abs_rho``, ``upper_bound``,
        ``equivalent`` flag, ``p_equiv``, TOST bounds (``tost_ci_low``,
        ``tost_ci_high``, ``p_tost_lower``, ``p_tost_upper``), diagnostic
        ``folded_upper_bound``, two-sided ``rho`` CI, clustering metadata, and counts.
    """
    if not (0.0 < thresh <= 1.0):
        raise ValueError(f"thresh must be in (0, 1]; got {thresh}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5) for TOST equivalence; got {alpha}")
    if n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    if method not in {"tost", "folded"}:
        raise ValueError(f"method must be 'tost' or 'folded'; got {method!r}")

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if len(x_arr) != len(y_arr):
        raise ValueError(
            f"x (len={len(x_arr)}) and y (len={len(y_arr)}) must have equal length."
        )

    if cluster_ids is not None:
        cid_raw = np.asarray(cluster_ids).ravel()
        if len(cid_raw) != len(x_arr):
            raise ValueError(
                f"cluster_ids (len={len(cid_raw)}) must match x (len={len(x_arr)})."
            )
    else:
        cid_raw = None

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[valid]
    yc = y_arr[valid]
    cid = cid_raw[valid] if cid_raw is not None else None
    n = len(xc)
    if n < 3:
        raise ValueError(
            f"Spearman equivalence test requires at least 3 valid pairs; got {n}."
        )

    obs_res = stats.spearmanr(xc, yc)
    obs_rho = float(obs_res.statistic)
    obs_p = float(obs_res.pvalue)
    obs_abs_rho = float(abs(obs_rho)) if np.isfinite(obs_rho) else float("nan")

    rng = np.random.default_rng(seed)
    boot_rho = np.empty(n_boot, dtype=np.float64)

    clustered = False
    n_clusters = n
    if cid is not None:
        unique_cids = pd.unique(cid)
        n_clusters = int(len(unique_cids))
        if n_clusters < 2:
            raise ValueError(
                f"Clustered Spearman bootstrap requires at least 2 clusters; found {n_clusters}."
            )
        if n_clusters < n:
            clustered = True
            cluster_indices = [
                np.nonzero(cid == cval)[0] for cval in unique_cids
            ]
            draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
            for b in range(n_boot):
                row_idx = np.concatenate([cluster_indices[c] for c in draws[b]])
                boot_rho[b] = _spearman_1d(xc[row_idx], yc[row_idx])

    if not clustered:
        chunk_size = 1000
        for start in range(0, n_boot, chunk_size):
            end = min(start + chunk_size, n_boot)
            c = end - start
            idx = rng.integers(0, n, size=(c, n))
            boot_rho[start:end] = _rowwise_spearman(xc[idx], yc[idx])

    valid_rho = boot_rho[np.isfinite(boot_rho)]
    n_valid = len(valid_rho)
    if n_valid == 0:
        raise ValueError(
            "All bootstrap resamples had zero variance; Spearman correlation undefined."
        )

    # Unfolded / signed TOST equivalence bounds at level alpha (two-sided 1 - 2*alpha CI)
    tost_ci_low = float(np.quantile(valid_rho, alpha))
    tost_ci_high = float(np.quantile(valid_rho, 1.0 - alpha))
    tost_upper_bound = float(max(-tost_ci_low, tost_ci_high))
    p_tost_lower = float((np.sum(valid_rho <= -thresh) + 1) / (n_valid + 1))
    p_tost_upper = float((np.sum(valid_rho >= thresh) + 1) / (n_valid + 1))
    p_tost = float(max(p_tost_lower, p_tost_upper))
    equivalent_tost = bool(tost_ci_low > -thresh and tost_ci_high < thresh)

    # Legacy folded |rho_s| upper bound (retained for diagnostic comparison)
    valid_abs_rho = np.abs(valid_rho)
    folded_upper_bound = float(np.quantile(valid_abs_rho, 1.0 - alpha))
    p_equiv_folded = float((np.sum(valid_abs_rho >= thresh) + 1) / (n_valid + 1))
    equivalent_folded = bool(folded_upper_bound < thresh)

    # Standard two-sided (1 - alpha) CI for signed rho
    rho_ci_low = float(np.quantile(valid_rho, alpha / 2.0))
    rho_ci_high = float(np.quantile(valid_rho, 1.0 - alpha / 2.0))

    if method == "tost":
        upper_bound = tost_upper_bound
        p_equiv = p_tost
        equivalent = equivalent_tost
    else:
        upper_bound = folded_upper_bound
        p_equiv = p_equiv_folded
        equivalent = equivalent_folded

    return {
        "rho": obs_rho,
        "abs_rho": obs_abs_rho,
        "spearman_p_two_sided": obs_p,
        "upper_bound": upper_bound,
        "threshold": float(thresh),
        "equivalent": equivalent,
        "p_equiv": p_equiv,
        "alpha": float(alpha),
        "method": method,
        "tost_ci_low": tost_ci_low,
        "tost_ci_high": tost_ci_high,
        "p_tost_lower": p_tost_lower,
        "p_tost_upper": p_tost_upper,
        "folded_upper_bound": folded_upper_bound,
        "p_equiv_folded": p_equiv_folded,
        "rho_ci_low": rho_ci_low,
        "rho_ci_high": rho_ci_high,
        "clustered": clustered,
        "n_clusters": n_clusters,
        "n_pairs": n,
        "n_boot": int(n_boot),
        "n_valid": n_valid,
    }


# ---------------------------------------------------------------------------
# 6. Multiplicity Control: Holm-Bonferroni (FWER) & Benjamini-Hochberg (FDR)
# ---------------------------------------------------------------------------


def _holm_bonferroni(pvals: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Holm-Bonferroni step-down adjusted p-values and rejection mask."""
    n = len(pvals)
    adj = np.full(n, np.nan, dtype=np.float64)
    rejected = np.zeros(n, dtype=bool)

    valid_idx = np.where(np.isfinite(pvals))[0]
    m = len(valid_idx)
    if m == 0:
        return adj, rejected

    valid_p = pvals[valid_idx]
    if np.any((valid_p < 0.0) | (valid_p > 1.0)):
        raise ValueError("All p-values must lie in [0, 1].")

    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[order]

    # Step-down monotone adjustment: p_adj_(i) = min(1, max_{j<=i} (m - j + 1) * p_(j))
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    scaled = multipliers * sorted_p
    sorted_adj = np.minimum(1.0, np.maximum.accumulate(scaled))

    inv_order = np.empty(m, dtype=np.int64)
    inv_order[order] = np.arange(m)
    valid_adj = sorted_adj[inv_order]

    adj[valid_idx] = valid_adj
    rejected[valid_idx] = valid_adj <= alpha
    return adj, rejected


def _benjamini_hochberg(pvals: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Benjamini-Hochberg step-up adjusted q-values and rejection mask."""
    n = len(pvals)
    adj = np.full(n, np.nan, dtype=np.float64)
    rejected = np.zeros(n, dtype=bool)

    valid_idx = np.where(np.isfinite(pvals))[0]
    m = len(valid_idx)
    if m == 0:
        return adj, rejected

    valid_p = pvals[valid_idx]
    if np.any((valid_p < 0.0) | (valid_p > 1.0)):
        raise ValueError("All p-values must lie in [0, 1].")

    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[order]

    # Step-up monotone adjustment: q_adj_(i) = min(1, min_{j>=i} (m / j) * p_(j))
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = (m / ranks) * sorted_p
    sorted_adj = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])

    inv_order = np.empty(m, dtype=np.int64)
    inv_order[order] = np.arange(m)
    valid_adj = sorted_adj[inv_order]

    adj[valid_idx] = valid_adj
    rejected[valid_idx] = valid_adj <= q
    return adj, rejected


def _unpack_pvals(
    pvals: Mapping[str, float] | Sequence[float] | np.ndarray | None,
    default_prefix: str,
) -> tuple[list[str], np.ndarray, bool]:
    """Unpack dict or sequence of p-values into (labels, array, is_mapping)."""
    if pvals is None:
        return [], np.array([], dtype=np.float64), False
    if isinstance(pvals, Mapping):
        labels = [str(k) for k in pvals.keys()]
        arr = np.asarray([float(v) for v in pvals.values()], dtype=np.float64)
        return labels, arr, True
    arr = np.asarray(pvals, dtype=np.float64).ravel()
    labels = [f"{default_prefix}{i + 1}" for i in range(len(arr))]
    return labels, arr, False


def apply_multiplicity_control(
    confirmatory_pvals: Mapping[str, float] | Sequence[float] | np.ndarray | None,
    exploratory_pvals: Mapping[str, float] | Sequence[float] | np.ndarray | None,
    alpha_fwer: float = 0.05,
    q_fdr: float = 0.05,
    *,
    expected_confirmatory_endpoints: Sequence[str] | None = None,
    strict_family: bool = False,
) -> dict[str, Any]:
    """Apply two-family multiplicity control per Section 5.5.

    - **Confirmatory Family (pre-registered primary endpoints for H1--H5):**
      Unified Holm-Bonferroni step-down procedure controlling FWER <= ``alpha_fwer``
      (default 0.05) across the exact enumerated confirmatory family (all sub-tests
      registered as confirmatory endpoints share one FWER budget, with no ad-hoc
      per-hypothesis threshold overrides).
    - **Exploratory Family (Ablations A1--A6):** Benjamini-Hochberg step-up
      procedure controlling FDR <= ``q_fdr`` (default 0.05).

    Parameters
    ----------
    confirmatory_pvals : Mapping[str, float] or Sequence[float] or None
        Raw p-values for the confirmatory hypothesis family.
    exploratory_pvals : Mapping[str, float] or Sequence[float] or None
        Raw p-values for the exploratory ablation family.
    alpha_fwer : float, default 0.05
        Target family-wise error rate for Holm-Bonferroni.
    q_fdr : float, default 0.05
        Target false discovery rate for Benjamini-Hochberg.
    expected_confirmatory_endpoints : Sequence[str] or None, optional
        Optional explicit pre-registered list of confirmatory endpoint names.
        When provided, verifies that ``confirmatory_pvals`` contains the exact
        pre-registered family so FWER accounting is auditable.
    strict_family : bool, default False
        If ``True`` and ``expected_confirmatory_endpoints`` does not match the
        supplied confirmatory keys, raises ``ValueError``; if ``False``, emits a
        ``UserWarning``.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``"confirmatory"``, ``"exploratory"``,
        ``"family_audit"``, and ``"combined_table"`` (a unified ``pd.DataFrame``
        ready for reporting).
    """
    if not (0.0 < alpha_fwer < 1.0):
        raise ValueError(f"alpha_fwer must be in (0, 1); got {alpha_fwer}")
    if not (0.0 < q_fdr < 1.0):
        raise ValueError(f"q_fdr must be in (0, 1); got {q_fdr}")

    conf_labels, conf_arr, conf_is_map = _unpack_pvals(confirmatory_pvals, "H")
    exp_labels, exp_arr, exp_is_map = _unpack_pvals(exploratory_pvals, "A")

    missing_endpoints: list[str] = []
    extra_endpoints: list[str] = []
    if expected_confirmatory_endpoints is not None:
        expected_list = [str(e) for e in expected_confirmatory_endpoints]
        expected_set = set(expected_list)
        observed_set = set(conf_labels)
        missing_endpoints = [e for e in expected_list if e not in observed_set]
        extra_endpoints = [e for e in conf_labels if e not in expected_set]
        if missing_endpoints or extra_endpoints:
            msg = (
                "Confirmatory multiplicity family mismatch: "
                f"missing={missing_endpoints}, unexpected={extra_endpoints}. "
                "All pre-registered confirmatory endpoints must be included in the "
                "Holm-Bonferroni family for valid FWER control."
            )
            if strict_family:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    conf_adj, conf_rej = _holm_bonferroni(conf_arr, alpha=alpha_fwer)
    exp_adj, exp_rej = _benjamini_hochberg(exp_arr, q=q_fdr)

    def _pack_family(
        labels: list[str],
        raw: np.ndarray,
        adj: np.ndarray,
        rej: np.ndarray,
        is_map: bool,
        family: str,
        method: str,
        threshold: float,
    ) -> dict[str, Any]:
        table = pd.DataFrame(
            {
                "hypothesis": labels,
                "family": [family] * len(labels),
                "method": [method] * len(labels),
                "raw_p": raw,
                "adjusted_p": adj,
                "threshold": [threshold] * len(labels),
                "rejected": rej.astype(bool),
            }
        )
        if is_map:
            raw_out: Any = {k: float(v) for k, v in zip(labels, raw)}
            adj_out: Any = {k: float(v) for k, v in zip(labels, adj)}
            rej_out: Any = {k: bool(v) for k, v in zip(labels, rej)}
        else:
            raw_out = [float(v) for v in raw]
            adj_out = [float(v) for v in adj]
            rej_out = [bool(v) for v in rej]

        n_valid_tests = int(np.sum(np.isfinite(raw)))
        return {
            "family": family,
            "method": method,
            "threshold": float(threshold),
            "family_size": n_valid_tests,
            "endpoints": list(labels),
            "n_tests": n_valid_tests,
            "n_rejected": int(np.sum(rej)),
            "raw_pvals": raw_out,
            "adjusted_pvals": adj_out,
            "rejected": rej_out,
            "table": table,
        }

    conf_res = _pack_family(
        conf_labels,
        conf_arr,
        conf_adj,
        conf_rej,
        conf_is_map,
        family="confirmatory",
        method="holm-bonferroni",
        threshold=alpha_fwer,
    )
    exp_res = _pack_family(
        exp_labels,
        exp_arr,
        exp_adj,
        exp_rej,
        exp_is_map,
        family="exploratory",
        method="benjamini-hochberg",
        threshold=q_fdr,
    )

    combined_table = pd.concat(
        [conf_res["table"], exp_res["table"]], ignore_index=True
    )

    family_audit = {
        "confirmatory_family_size": conf_res["family_size"],
        "confirmatory_endpoints": list(conf_labels),
        "exploratory_family_size": exp_res["family_size"],
        "exploratory_endpoints": list(exp_labels),
        "expected_confirmatory_endpoints": (
            None
            if expected_confirmatory_endpoints is None
            else [str(e) for e in expected_confirmatory_endpoints]
        ),
        "missing_confirmatory_endpoints": missing_endpoints,
        "unexpected_confirmatory_endpoints": extra_endpoints,
        "family_complete": len(missing_endpoints) == 0 and len(extra_endpoints) == 0,
    }

    return {
        "confirmatory": conf_res,
        "exploratory": exp_res,
        "family_audit": family_audit,
        "combined_table": combined_table,
    }
