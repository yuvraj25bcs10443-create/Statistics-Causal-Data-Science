"""Tests for A/B experimentation, SRM, CUPED, FDR, and Doubly-Robust uplift."""

from ab_causal.benchmark import run_benchmark
from ab_causal.experimentation import benjamini_hochberg_fdr, check_srm


def test_srm_and_fdr_control():
    assert check_srm(5010, 4990)["srm_detected"] is False
    assert check_srm(5400, 4600)["srm_detected"] is True
    assert benjamini_hochberg_fdr([0.002, 0.015, 0.045, 0.30], alpha=0.05) == [True, True, False, False]


def test_cuped_and_uplift_benchmark():
    metrics = run_benchmark()
    assert metrics["cuped"]["variance_reduction_pct"] > 0.75
    assert metrics["cuped"]["cuped"]["p_value"] < metrics["cuped"]["raw"]["p_value"]
    assert metrics["causal_uplift"]["top_quartile_targeted_cate"] > metrics["causal_uplift"]["overall_mean_cate"]
