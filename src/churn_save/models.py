"""Calibrated churn model and uplift learners (T-learner, X-learner)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score


def _gbm_clf(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=60,
        l2_regularization=1.0, random_state=seed,
    )  # fmt: skip


def _gbm_reg(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.05, max_depth=3, min_samples_leaf=80,
        l2_regularization=1.0, random_state=seed,
    )  # fmt: skip


# ------------------------------------------------------------------------------ churn risk


@dataclass
class ChurnModel:
    """Baseline churn risk: P(churn within the outcome window | features, no outreach).

    Trained on *untreated* customers only, so the score means "will leave if we do nothing".
    ``calibration='isotonic'`` wraps the booster in 5-fold cross-fitted isotonic calibration;
    ``None`` leaves the raw booster scores (used to measure what calibration buys).
    """

    calibration: Literal["isotonic", "sigmoid"] | None = "isotonic"
    seed: int = 0
    model_: object = field(default=None, init=False, repr=False)

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> ChurnModel:
        base = _gbm_clf(self.seed)
        if self.calibration is None:
            self.model_ = base.fit(x, y)
        else:
            self.model_ = CalibratedClassifierCV(base, method=self.calibration, cv=5).fit(x, y)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("model is not fitted")
        return np.asarray(self.model_.predict_proba(x))[:, 1]  # type: ignore[attr-defined]


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of predicted probability vs observed churn rate."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    out = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return out.reset_index()


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum())


def churn_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


# ----------------------------------------------------------------------------- uplift


@dataclass
class UpliftModel:
    """Estimates the *reduction* in churn probability caused by outreach, per customer.

    ``learner='t'``: fit separate churn models on treated and control rows and subtract.
    ``learner='x'``: Kunzel et al. (2019). Impute each unit's missing counterfactual with the
    other arm's model, regress those imputed effects, and blend with the propensity.
    Treatment is randomized, so the propensity is the known assignment rate.
    """

    learner: Literal["t", "x"] = "t"
    propensity: float = 0.5
    seed: int = 0
    mu0_: HistGradientBoostingClassifier | None = field(default=None, init=False, repr=False)
    mu1_: HistGradientBoostingClassifier | None = field(default=None, init=False, repr=False)
    tau0_: HistGradientBoostingRegressor | None = field(default=None, init=False, repr=False)
    tau1_: HistGradientBoostingRegressor | None = field(default=None, init=False, repr=False)

    def fit(self, x: pd.DataFrame, treated: np.ndarray, churned: np.ndarray) -> UpliftModel:
        t = np.asarray(treated).astype(bool)
        y = np.asarray(churned).astype(int)
        if t.all() or (~t).all():
            raise ValueError("need both treated and control rows")
        self.mu0_ = _gbm_clf(self.seed).fit(x[~t], y[~t])
        self.mu1_ = _gbm_clf(self.seed + 1).fit(x[t], y[t])
        if self.learner == "x":
            m0_on_t = self.mu0_.predict_proba(x[t])[:, 1]
            m1_on_c = self.mu1_.predict_proba(x[~t])[:, 1]
            # effect on churn *reduction*: control-arm churn minus treated-arm churn
            d1 = m0_on_t - y[t]
            d0 = y[~t] - m1_on_c
            self.tau1_ = _gbm_reg(self.seed + 2).fit(x[t], d1)
            self.tau0_ = _gbm_reg(self.seed + 3).fit(x[~t], d0)
        return self

    def predict_churn_arms(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Outcome-model churn probabilities (control arm, treated arm), used for DR evaluation."""
        if self.mu0_ is None or self.mu1_ is None:
            raise RuntimeError("model is not fitted")
        return self.mu0_.predict_proba(x)[:, 1], self.mu1_.predict_proba(x)[:, 1]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predicted drop in churn probability if contacted (positive means outreach helps)."""
        if self.mu0_ is None or self.mu1_ is None:
            raise RuntimeError("model is not fitted")
        if self.learner == "t":
            return self.mu0_.predict_proba(x)[:, 1] - self.mu1_.predict_proba(x)[:, 1]
        if self.tau0_ is None or self.tau1_ is None:
            raise RuntimeError("model is not fitted")
        g = self.propensity
        return g * self.tau0_.predict(x) + (1.0 - g) * self.tau1_.predict(x)


# ------------------------------------------------------------------------- Qini / AUUC


def qini_curve(score: np.ndarray, treated: np.ndarray, churned: np.ndarray) -> pd.DataFrame:
    """Cumulative incremental *retained customers* when contacting the top-k by ``score``.

    Radcliffe's Qini: Q(k) = R_T(k) - R_C(k) * N_T(k) / N_C(k), where R are retained counts
    among treated (T) and control (C) rows in the top k. Evaluated on a held-out randomized set.
    """
    order = np.argsort(-np.asarray(score), kind="stable")
    t = np.asarray(treated)[order].astype(float)
    retained = 1.0 - np.asarray(churned)[order].astype(float)
    n_t = np.cumsum(t)
    n_c = np.cumsum(1.0 - t)
    r_t = np.cumsum(t * retained)
    r_c = np.cumsum((1.0 - t) * retained)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, r_t - r_c * n_t / np.where(n_c > 0, n_c, 1.0), 0.0)
    n = len(order)
    frac = np.arange(1, n + 1) / n
    return pd.DataFrame(
        {"fraction": np.r_[0.0, frac], "qini": np.r_[0.0, q], "random": np.r_[0.0, frac * q[-1]]}
    )


def auuc(curve: pd.DataFrame) -> float:
    """Area under the Qini curve, in retained-customer units, with the x axis as a fraction."""
    return float(np.trapezoid(curve["qini"], curve["fraction"]))


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and the random-targeting line (positive beats random)."""
    return float(np.trapezoid(curve["qini"] - curve["random"], curve["fraction"]))
