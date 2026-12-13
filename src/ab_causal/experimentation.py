"""Statistical A/B testing: power analysis, SRM checks, CUPED, bootstrap CIs, and BH-FDR."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import chisquare, norm, ttest_ind


def required_sample_size_proportions(
    p_base: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute per-variant sample size for a two-sided two-proportion z-test."""
    p2 = p_base + mde_abs
    p_bar = 0.5 * (p_base + p2)
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_beta = norm.ppf(power)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p_base * (1.0 - p_base) + p2 * (1.0 - p2))
    ) ** 2
    return int(math.ceil(num / (mde_abs ** 2)))


def check_srm(n_control: int, n_treat: int, expected_treat_share: float = 0.5, alpha: float = 0.001) -> dict[str, object]:
    """Detect Sample Ratio Mismatch (SRM) via Pearson chi-square goodness-of-fit."""
    total = n_control + n_treat
    expected = [total * (1.0 - expected_treat_share), total * expected_treat_share]
    stat, p_val = chisquare([n_control, n_treat], f_exp=expected)
    return {
        "n_control": n_control,
        "n_treat": n_treat,
        "chi2_stat": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "srm_detected": bool(p_val < alpha),
    }


def welch_ttest_ab(control: np.ndarray, treat: np.ndarray, alpha: float = 0.05) -> dict[str, float | bool]:
    """Run two-sided Welch t-test and return effect size and significance."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treat, dtype=float)
    stat, p_val = ttest_ind(t, c, equal_var=False)
    diff = float(np.mean(t) - np.mean(c))
    se = math.sqrt(float(np.var(t, ddof=1)) / len(t) + float(np.var(c, ddof=1)) / len(c))
    return {
        "control_mean": round(float(np.mean(c)), 4),
        "treat_mean": round(float(np.mean(t)), 4),
        "ate_diff": round(diff, 4),
        "std_error": round(se, 4),
        "t_stat": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "significant": bool(p_val < alpha),
    }


def cuped_adjust(
    y_control: np.ndarray,
    x_control: np.ndarray,
    y_treat: np.ndarray,
    x_treat: np.ndarray,
) -> dict[str, object]:
    """Apply CUPED variance reduction using pre-experiment covariate X."""
    y_c = np.asarray(y_control, dtype=float)
    x_c = np.asarray(x_control, dtype=float)
    y_t = np.asarray(y_treat, dtype=float)
    x_t = np.asarray(x_treat, dtype=float)

    y_all = np.concatenate([y_c, y_t])
    x_all = np.concatenate([x_c, x_t])
    var_x = float(np.var(x_all, ddof=1))
    cov_xy = float(np.cov(y_all, x_all, ddof=1)[0, 1]) if var_x > 0 else 0.0
    theta = cov_xy / var_x if var_x > 0 else 0.0
    x_mean = float(np.mean(x_all))

    y_c_adj = y_c - theta * (x_c - x_mean)
    y_t_adj = y_t - theta * (x_t - x_mean)

    raw_res = welch_ttest_ab(y_c, y_t)
    cuped_res = welch_ttest_ab(y_c_adj, y_t_adj)

    raw_var = float(np.var(y_c, ddof=1) / len(y_c) + np.var(y_t, ddof=1) / len(y_t))
    adj_var = float(np.var(y_c_adj, ddof=1) / len(y_c_adj) + np.var(y_t_adj, ddof=1) / len(y_t_adj))
    var_reduction = (raw_var - adj_var) / max(raw_var, 1e-12)

    return {
        "theta": round(theta, 4),
        "variance_reduction_pct": round(var_reduction, 4),
        "raw": raw_res,
        "cuped": cuped_res,
    }


def bootstrap_mean_diff_ci(
    control: np.ndarray,
    treat: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for mean(treat) - mean(control)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treat, dtype=float)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        c_s = rng.choice(c, size=len(c), replace=True)
        t_s = rng.choice(t, size=len(t), replace=True)
        diffs[i] = np.mean(t_s) - np.mean(c_s)
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return round(float(lo), 4), round(float(hi), 4)


def benjamini_hochberg_fdr(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Return boolean rejection mask controlling False Discovery Rate at level alpha."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    max_k = -1
    for rank, (_, p) in enumerate(indexed, start=1):
        if p <= (rank / m) * alpha:
            max_k = rank
    rejected = [False] * m
    if max_k > 0:
        for rank, (orig_idx, _) in enumerate(indexed[:max_k], start=1):
            rejected[orig_idx] = True
    return rejected
