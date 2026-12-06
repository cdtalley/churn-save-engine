"""Contact policies and their evaluation on a randomized holdout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    """What a contact costs and how many contacts the budget allows."""

    cost_per_contact: float = 150.0
    budget: float = 0.0  # total outreach spend allowed; <= 0 means no contacts

    @property
    def max_contacts(self) -> int:
        return max(0, int(self.budget // self.cost_per_contact))


def expected_net_value(uplift: np.ndarray, value: np.ndarray, cost: float) -> np.ndarray:
    """Expected retained revenue from contacting, minus the cost of the contact."""
    return np.asarray(uplift) * np.asarray(value) - cost


def uplift_policy(uplift: np.ndarray, value: np.ndarray, econ: Economics) -> np.ndarray:
    """Contact by expected net value, only where it is positive, within the budget."""
    net = expected_net_value(uplift, value, econ.cost_per_contact)
    mask = np.zeros(len(net), dtype=bool)
    k = econ.max_contacts
    if k == 0:
        return mask
    order = np.argsort(-net, kind="stable")[:k]
    mask[order[net[order] > 0]] = True
    return mask


def risk_policy(p_churn: np.ndarray, econ: Economics) -> np.ndarray:
    """The common baseline: spend the whole budget on the highest churn risk."""
    mask = np.zeros(len(p_churn), dtype=bool)
    k = econ.max_contacts
    if k:
        mask[np.argsort(-np.asarray(p_churn), kind="stable")[:k]] = True
    return mask


def ipw_unit_scores(frame: pd.DataFrame, propensity: float) -> np.ndarray:
    """Per-customer inverse-propensity score whose sum over a set estimates its incremental value.

    Outreach was randomized with a known probability, so the inverse-propensity-weighted
    difference of retained revenue between treated and control rows is unbiased for the revenue
    created by contacting the selected customers (versus not contacting them).
    """
    t = frame["treated"].to_numpy(dtype=float)
    retained_value = (1.0 - frame["churned"].to_numpy(dtype=float)) * frame[
        "annual_value"
    ].to_numpy()
    return (t / propensity - (1.0 - t) / (1.0 - propensity)) * retained_value


def dr_unit_scores(
    frame: pd.DataFrame, propensity: float, churn_control: np.ndarray, churn_treated: np.ndarray
) -> np.ndarray:
    """Doubly robust (AIPW) per-customer scores: same target as IPW, much lower variance.

    ``churn_control`` / ``churn_treated`` are outcome-model predictions fitted on *other* data.
    Because assignment is randomized with a known propensity the estimate stays unbiased even if
    those models are wrong; good models only shrink the noise.
    """
    t = frame["treated"].to_numpy(dtype=float)
    r = 1.0 - frame["churned"].to_numpy(dtype=float)
    ret1, ret0 = 1.0 - np.asarray(churn_treated), 1.0 - np.asarray(churn_control)
    corr = t * (r - ret1) / propensity - (1.0 - t) * (r - ret0) / (1.0 - propensity)
    return (ret1 - ret0 + corr) * frame["annual_value"].to_numpy()


def ipw_incremental_retained(frame: pd.DataFrame, mask: np.ndarray, propensity: float) -> float:
    """IPW estimate of incremental retained revenue from contacting ``mask``."""
    return float(ipw_unit_scores(frame, propensity)[np.asarray(mask, dtype=bool)].sum())


def expected_incremental_retained(frame: pd.DataFrame, mask: np.ndarray) -> float:
    """Noise-free value from the synthetic ground truth (not available on real data)."""
    sel = frame[np.asarray(mask)]
    return float((sel["true_uplift"] * sel["annual_value"]).sum())


def evaluate_policy(
    frame: pd.DataFrame,
    mask: np.ndarray,
    econ: Economics,
    propensity: float,
    dr_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Spend, measured incremental revenue (IPW, and DR when scores are given) and truth."""
    mask = np.asarray(mask, dtype=bool)
    spend = float(mask.sum() * econ.cost_per_contact)
    gross = ipw_incremental_retained(frame, mask, propensity)
    oracle_gross = expected_incremental_retained(frame, mask)
    out = {
        "contacts": int(mask.sum()),
        "spend": spend,
        "incremental_retained_revenue": gross,
        "net_incremental_revenue": gross - spend,
        "expected_incremental_retained_revenue": oracle_gross,
        "expected_net_incremental_revenue": oracle_gross - spend,
    }
    if dr_scores is not None:
        dr = float(np.asarray(dr_scores)[mask].sum())
        out["incremental_retained_revenue_dr"] = dr
        out["net_incremental_revenue_dr"] = dr - spend
    return out


def paired_bootstrap_diff(
    unit_scores: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    econ: Economics,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """95% CI for net revenue of policy A minus policy B, resampling customers.

    ``unit_scores`` are per-customer IPW or DR scores (see :func:`dr_unit_scores`).
    """
    rng = np.random.default_rng(seed)
    a = np.where(mask_a, unit_scores - econ.cost_per_contact, 0.0)
    b = np.where(mask_b, unit_scores - econ.cost_per_contact, 0.0)
    n = len(unit_scores)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].sum() - b[idx].sum()
    return {
        "diff": float(a.sum() - b.sum()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }
