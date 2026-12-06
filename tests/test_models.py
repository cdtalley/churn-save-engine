from __future__ import annotations

import numpy as np
import pytest

from churn_save.features import FEATURE_COLUMNS
from churn_save.models import (
    ChurnModel,
    UpliftModel,
    auuc,
    calibration_table,
    churn_metrics,
    expected_calibration_error,
    qini_coefficient,
    qini_curve,
)


def test_churn_model_beats_chance_and_is_a_probability(small_frame) -> None:
    ctrl = small_frame[small_frame["treated"] == 0]
    half = len(ctrl) // 2
    tr, te = ctrl.iloc[:half], ctrl.iloc[half:]
    m = ChurnModel().fit(tr[list(FEATURE_COLUMNS)], tr["churned"].to_numpy())
    p = m.predict_proba(te[list(FEATURE_COLUMNS)])
    assert ((p >= 0) & (p <= 1)).all()
    metrics = churn_metrics(te["churned"].to_numpy(), p)
    assert metrics["auc"] > 0.68
    assert metrics["brier"] < te["churned"].mean() * (1 - te["churned"].mean())


def test_unfitted_models_raise() -> None:
    with pytest.raises(RuntimeError):
        ChurnModel().predict_proba(None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        UpliftModel().predict(None)  # type: ignore[arg-type]


def test_calibration_table_and_ece_on_perfectly_calibrated_scores() -> None:
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    t = calibration_table(y, p)
    assert len(t) == 10 and t["n"].sum() == 20000
    assert expected_calibration_error(y, p) < 0.02


def test_ece_detects_overconfidence() -> None:
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    over = np.clip(p * 1.0 + (p - 0.5) * 0.8, 0.001, 0.999)
    assert expected_calibration_error(y, over) > expected_calibration_error(y, p) + 0.03


def _toy(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    treated = rng.random(n) < 0.5
    tau = np.where(rng.random(n) < 0.3, 0.5, 0.0)  # 30% persuadable
    churn_p = 0.4 - tau * treated
    churned = (rng.random(n) < churn_p).astype(int)
    return tau, treated.astype(int), churned


def test_qini_curve_endpoints_and_perfect_ranking_beats_random() -> None:
    tau, t, y = _toy()
    perfect = qini_curve(tau + 1e-6 * np.arange(len(tau)), t, y)
    rnd = qini_curve(np.random.default_rng(3).random(len(tau)), t, y)
    assert perfect["qini"].iloc[0] == 0 and perfect["fraction"].iloc[-1] == 1.0
    assert qini_coefficient(perfect) > 0.0
    assert abs(qini_coefficient(rnd)) < qini_coefficient(perfect) / 3
    assert auuc(perfect) > auuc(rnd)


def test_reversed_ranking_has_negative_qini() -> None:
    tau, t, y = _toy(seed=2)
    worst = qini_curve(-tau + 1e-6 * np.arange(len(tau)), t, y)
    assert qini_coefficient(worst) < 0


@pytest.mark.parametrize("learner", ["t", "x"])
def test_uplift_learners_rank_better_than_random(small_frame, learner: str) -> None:
    feats = list(FEATURE_COLUMNS)
    n = len(small_frame)
    tr, te = small_frame.iloc[: n * 2 // 3], small_frame.iloc[n * 2 // 3 :]
    m = UpliftModel(learner=learner).fit(  # type: ignore[arg-type]
        tr[feats], tr["treated"].to_numpy(), tr["churned"].to_numpy()
    )
    s = m.predict(te[feats])
    assert s.shape == (len(te),)
    corr = np.corrcoef(s, te["true_uplift"].to_numpy())[0, 1]
    assert corr > 0.2


def test_uplift_requires_both_arms(small_frame) -> None:
    feats = list(FEATURE_COLUMNS)
    with pytest.raises(ValueError):
        UpliftModel().fit(
            small_frame[feats], np.ones(len(small_frame)), small_frame["churned"].to_numpy()
        )
