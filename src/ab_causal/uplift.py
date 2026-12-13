"""Heterogeneous treatment effect (CATE) estimators: T-Learner and Doubly-Robust AIPW."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge


class TLearnerCATE:
    """Two-model T-Learner estimating tau(x) = E[Y|T=1,X=x] - E[Y|T=0,X=x]."""

    def __init__(self, base_regressor=None) -> None:
        self.base_regressor = base_regressor or HistGradientBoostingRegressor(max_depth=4, random_state=42)
        self.m0 = clone(self.base_regressor)
        self.m1 = clone(self.base_regressor)

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> "TLearnerCATE":
        self.m0.fit(x[t == 0], y[t == 0])
        self.m1.fit(x[t == 1], y[t == 1])
        return self

    def predict_cate(self, x: np.ndarray) -> np.ndarray:
        return self.m1.predict(x) - self.m0.predict(x)


class DoublyRobustCATE:
    """AIPW Doubly-Robust CATE estimator combining propensity and outcome models."""

    def __init__(self) -> None:
        self.propensity = LogisticRegression(max_iter=500, random_state=42)
        self.mu0 = Ridge(alpha=1.0)
        self.mu1 = Ridge(alpha=1.0)
        self.cate_model = HistGradientBoostingRegressor(max_depth=3, random_state=42)

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> "DoublyRobustCATE":
        self.propensity.fit(x, t)
        e_hat = np.clip(self.propensity.predict_proba(x)[:, 1], 0.05, 0.95)
        self.mu0.fit(x[t == 0], y[t == 0])
        self.mu1.fit(x[t == 1], y[t == 1])

        mu0_hat = self.mu0.predict(x)
        mu1_hat = self.mu1.predict(x)

        # Augmented inverse probability weighted pseudo-outcome
        pseudo_y = (
            (mu1_hat - mu0_hat)
            + t * (y - mu1_hat) / e_hat
            - (1.0 - t) * (y - mu0_hat) / (1.0 - e_hat)
        )
        self.cate_model.fit(x, pseudo_y)
        return self

    def predict_cate(self, x: np.ndarray) -> np.ndarray:
        return self.cate_model.predict(x)
