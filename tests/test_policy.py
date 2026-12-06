from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn_save.policy import (
    Economics,
    dr_unit_scores,
    evaluate_policy,
    expected_net_value,
    ipw_incremental_retained,
    ipw_unit_scores,
    paired_bootstrap_diff,
    risk_policy,
    uplift_policy,
)


def test_max_contacts_from_budget() -> None:
    assert Economics(100.0, 1050.0).max_contacts == 10
    assert Economics(100.0, 0.0).max_contacts == 0
    assert Economics(100.0, -5.0).max_contacts == 0


def test_expected_net_value() -> None:
    net = expected_net_value(np.array([0.1, 0.5]), np.array([1000.0, 1000.0]), 150.0)
    assert net.tolist() == [-50.0, 350.0]


def test_uplift_policy_respects_budget_and_skips_negative_value() -> None:
    uplift = np.array([0.5, 0.4, 0.3, 0.01, 0.2])
    value = np.array([1000.0, 1000.0, 1000.0, 1000.0, 100.0])
    mask = uplift_policy(uplift, value, Economics(100.0, 300.0))
    assert mask.sum() == 3 and mask[:3].all()
    wide = uplift_policy(uplift, value, Economics(100.0, 100000.0))
    assert wide.tolist() == [True, True, True, False, False]  # net <= 0 never contacted


def test_uplift_policy_zero_budget_contacts_nobody() -> None:
    assert not uplift_policy(np.array([0.9]), np.array([1e6]), Economics(10.0, 0.0)).any()


def test_risk_policy_takes_top_risk_and_spends_the_budget() -> None:
    p = np.array([0.1, 0.9, 0.5, 0.8])
    mask = risk_policy(p, Economics(10.0, 20.0))
    assert mask.tolist() == [False, True, False, True]


def test_policies_differ_when_risk_and_response_differ() -> None:
    risk = np.array([0.95, 0.90, 0.5, 0.45])  # the two riskiest are lost causes
    uplift = np.array([0.0, 0.01, 0.30, 0.30])
    value = np.full(4, 2000.0)
    econ = Economics(100.0, 200.0)
    assert risk_policy(risk, econ).tolist() == [True, True, False, False]
    assert uplift_policy(uplift, value, econ).tolist() == [False, False, True, True]


def _randomized_frame(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    treated = (rng.random(n) < 0.5).astype(int)
    value = np.full(n, 1000.0)
    uplift = np.where(np.arange(n) % 2 == 0, 0.3, 0.0)
    churn = (rng.random(n) < 0.4 - uplift * treated).astype(int)
    return pd.DataFrame(
        {"treated": treated, "churned": churn, "annual_value": value, "true_uplift": uplift}
    )


def test_ipw_estimate_is_unbiased_on_a_known_effect() -> None:
    f = _randomized_frame()
    mask = np.arange(len(f)) % 2 == 0  # the persuadables
    est = ipw_incremental_retained(f, mask, 0.5)
    truth = 0.3 * 1000.0 * mask.sum()
    assert est == pytest.approx(truth, rel=0.1)
    nothing = ipw_incremental_retained(f, ~mask, 0.5)
    assert abs(nothing) < 0.1 * truth


def test_evaluate_policy_accounts_for_spend() -> None:
    f = _randomized_frame(4000)
    mask = np.arange(len(f)) % 2 == 0
    econ = Economics(50.0, 50.0 * mask.sum())
    ev = evaluate_policy(f, mask, econ, 0.5)
    assert ev["contacts"] == mask.sum()
    assert ev["spend"] == 50.0 * mask.sum()
    assert ev["net_incremental_revenue"] == pytest.approx(
        ev["incremental_retained_revenue"] - ev["spend"]
    )
    assert ev["expected_incremental_retained_revenue"] == pytest.approx(0.3 * 1000 * mask.sum())


def test_paired_bootstrap_ci_brackets_the_point_estimate() -> None:
    f = _randomized_frame(6000, seed=3)
    good = np.arange(len(f)) % 2 == 0
    bad = ~good
    econ = Economics(50.0, 50.0 * good.sum())
    d = paired_bootstrap_diff(ipw_unit_scores(f, 0.5), good, bad, econ, n_boot=200)
    assert d["ci_low"] < d["diff"] < d["ci_high"]
    assert d["ci_low"] > 0  # the good policy clearly beats the bad one here


def test_doubly_robust_is_unbiased_with_bad_models_and_lower_variance_with_good_ones() -> None:
    f = _randomized_frame(40000, seed=4)
    mask = np.arange(len(f)) % 2 == 0
    truth = 0.3 * 1000.0 * mask.sum()
    base = 0.4 - np.where(mask, 0.0, 0.0)
    wrong = dr_unit_scores(f, 0.5, np.full(len(f), 0.1), np.full(len(f), 0.1))
    assert wrong[mask].sum() == pytest.approx(truth, rel=0.12)  # unbiased despite bad models
    good_c = np.full(len(f), base[0])
    good_t = np.where(mask, 0.1, 0.4)
    good = dr_unit_scores(f, 0.5, good_c, good_t)
    ipw = ipw_unit_scores(f, 0.5)
    assert good[mask].sum() == pytest.approx(truth, rel=0.06)
    assert good.std() < ipw.std()
