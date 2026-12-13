# Statistics & Causal Data Science (`ab_causal`)

[![CI](https://github.com/yuvraj25bcs10443-create/Statistics-Causal-Data-Science/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvraj25bcs10443-create/Statistics-Causal-Data-Science/actions/workflows/ci.yml)

Statistical experimentation and causal inference toolkit featuring two-proportion power calculation, Pearson $\chi^2$ Sample Ratio Mismatch (`check_srm`), **CUPED** pre-period variance reduction, Benjamini-Hochberg FDR control, percentile bootstrap CIs, and **Doubly-Robust (AIPW)** + **T-Learner** CATE uplift modeling.

## Verified Benchmark
| Metric | Result |
| :--- | :--- |
| CUPED Variance Reduction | `86.82%` reduction (`std_error`: `0.4018` $\rightarrow$ `0.1458`, $p$: `0.0486` $\rightarrow$ `0.0`) |
| Doubly-Robust CATE Uplift (`PEHE`) | `0.3925` (`T-Learner`: `0.3675`) |
| Top-Quartile Targeted Lift vs. Overall Mean | `1.8768` vs. `0.5576` (`3.36x` targeting gain) |

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m ab_causal.benchmark
```
