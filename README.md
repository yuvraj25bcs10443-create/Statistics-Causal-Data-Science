# A/B Experimentation, CUPED & Causal Uplift Engine

Statistical experimentation and causal inference toolkit featuring two-proportion power calculation, Pearson $\chi^2$ Sample Ratio Mismatch (SRM) checks, CUPED variance reduction, Benjamini-Hochberg FDR control, percentile bootstrap CIs, and Doubly-Robust (AIPW) CATE uplift estimation.

## Quickstart

```bash
pytest -v
PYTHONPATH=src python -m ab_causal.benchmark
```
