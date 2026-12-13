"""A/B experimentation, CUPED variance reduction, and causal uplift estimation."""

from .experimentation import (
    benjamini_hochberg_fdr,
    bootstrap_mean_diff_ci,
    check_srm,
    cuped_adjust,
    required_sample_size_proportions,
    welch_ttest_ab,
)
from .uplift import DoublyRobustCATE, TLearnerCATE

__all__ = [
    "DoublyRobustCATE",
    "TLearnerCATE",
    "benjamini_hochberg_fdr",
    "bootstrap_mean_diff_ci",
    "check_srm",
    "cuped_adjust",
    "required_sample_size_proportions",
    "welch_ttest_ab",
]
