"""Benchmark for power, CUPED variance reduction, FDR control, and Doubly-Robust uplift."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .experimentation import (
    benjamini_hochberg_fdr,
    bootstrap_mean_diff_ci,
    check_srm,
    cuped_adjust,
    required_sample_size_proportions,
)
from .uplift import DoublyRobustCATE, TLearnerCATE


def run_benchmark() -> dict[str, Any]:
    """Run A/B CUPED variance-reduction and observational Doubly-Robust CATE benchmark."""
    rng = np.random.default_rng(42)

    # 1) CUPED A/B experiment (subtle true lift +0.85 hidden in pre-period noise)
    n = 1500
    x_pre_c = rng.normal(50.0, 12.0, size=n)
    x_pre_t = rng.normal(50.0, 12.0, size=n)
    y_c = 0.85 * x_pre_c + rng.normal(0.0, 4.0, size=n)
    y_t = 0.85 * x_pre_t + 0.85 + rng.normal(0.0, 4.0, size=n)

    srm_ok = check_srm(n, n)
    cuped_res = cuped_adjust(y_c, x_pre_c, y_t, x_pre_t)
    boot_ci = bootstrap_mean_diff_ci(y_c, y_t, n_boot=400, seed=42)
    sample_n = required_sample_size_proportions(p_base=0.10, mde_abs=0.015, alpha=0.05, power=0.80)
    fdr_mask = benjamini_hochberg_fdr([0.001, 0.018, 0.042, 0.21, 0.65], alpha=0.05)

    # 2) Confounded observational CATE uplift benchmark
    m = 2500
    x_obs = rng.normal(0.0, 1.0, size=(m, 4))
    prop = 1.0 / (1.0 + np.exp(-(0.8 * x_obs[:, 0] - 0.5 * x_obs[:, 1])))
    t_obs = rng.binomial(1, prop)
    true_tau = 1.5 * np.maximum(0.0, x_obs[:, 0]) + 0.8 * (x_obs[:, 1] > 0).astype(float) - 0.4
    y_obs = 2.0 + 1.2 * x_obs[:, 0] - 0.7 * x_obs[:, 2] + t_obs * true_tau + rng.normal(0.0, 0.6, size=m)

    split = 1800
    dr = DoublyRobustCATE().fit(x_obs[:split], t_obs[:split], y_obs[:split])
    tl = TLearnerCATE().fit(x_obs[:split], t_obs[:split], y_obs[:split])

    tau_te = true_tau[split:]
    dr_pred = dr.predict_cate(x_obs[split:])
    tl_pred = tl.predict_cate(x_obs[split:])

    dr_pehe = float(np.sqrt(np.mean((dr_pred - tau_te) ** 2)))
    tl_pehe = float(np.sqrt(np.mean((tl_pred - tau_te) ** 2)))
    top_q_idx = dr_pred >= np.quantile(dr_pred, 0.75)
    top_quartile_tau = float(np.mean(tau_te[top_q_idx]))
    overall_tau = float(np.mean(tau_te))

    return {
        "required_n_per_arm_mde_1_5pct": sample_n,
        "srm_check": srm_ok,
        "cuped": cuped_res,
        "raw_bootstrap_95_ci": list(boot_ci),
        "bh_fdr_rejected": fdr_mask,
        "causal_uplift": {
            "doubly_robust_pehe": round(dr_pehe, 4),
            "t_learner_pehe": round(tl_pehe, 4),
            "overall_mean_cate": round(overall_tau, 4),
            "top_quartile_targeted_cate": round(top_quartile_tau, 4),
        },
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
