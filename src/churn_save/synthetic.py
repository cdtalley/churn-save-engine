"""Synthetic subscription business with a randomized outreach pilot.

Everything here is generated, no real customer data. The data-generating process is built so
that the *risk* of churn and the *response to outreach* are different things:

* **Persuadables**: mid-risk, price-sensitive customers (monthly billing, no autopay, expiring
  promo, smaller plans). Outreach cuts their churn probability a lot.
* **Lost causes**: very high risk and disengaged. Outreach barely moves them.
* **Sure things**: low risk. They stay either way.
* **Sleeping dogs**: highly engaged enterprise accounts. Unprompted outreach slightly *raises*
  their churn probability.

Ground truth (`p_control`, `p_treated`, `true_uplift`) is kept in a separate table and is only
used to *evaluate* models, never to fit them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PLANS: tuple[str, ...] = ("basic", "pro", "enterprise")
PLAN_MRR: dict[str, float] = {"basic": 29.0, "pro": 99.0, "enterprise": 399.0}
OUTCOME_WINDOW_DAYS = 90
HISTORY_DAYS = 90


@dataclass(frozen=True)
class SimConfig:
    """Parameters of the synthetic business."""

    n_customers: int = 30_000
    seed: int = 42
    cutoff: str = "2025-06-30"
    treat_prob: float = 0.5
    cost_per_contact: float = 40.0


@dataclass
class Dataset:
    """Raw tables, as a warehouse would hold them at the end of the outcome window."""

    config: SimConfig
    customers: pd.DataFrame
    events: pd.DataFrame
    outreach: pd.DataFrame
    outcomes: pd.DataFrame
    truth: pd.DataFrame

    @property
    def cutoff(self) -> pd.Timestamp:
        return pd.Timestamp(self.config.cutoff)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _segment_events(
    rng: np.random.Generator,
    ids: np.ndarray,
    rate_per_day: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    kind: str,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Poisson events between ``start`` and ``end`` (days relative to the cutoff)."""
    length = np.clip(end - start, 0.0, None)
    counts = rng.poisson(rate_per_day * length)
    rep = np.repeat(np.arange(len(ids)), counts)
    offset = start[rep] + rng.random(len(rep)) * length[rep]
    ts = cutoff + pd.to_timedelta(offset, unit="D")
    return pd.DataFrame({"customer_id": ids[rep], "ts": ts, "kind": kind})


def generate_dataset(config: SimConfig | None = None) -> Dataset:
    """Generate customers, usage events, a randomized outreach pilot and outcomes."""
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_customers
    cutoff = pd.Timestamp(cfg.cutoff)
    ids = np.arange(1, n + 1)

    plan_idx = rng.choice(3, size=n, p=[0.50, 0.35, 0.15])
    plan = np.array(PLANS)[plan_idx]
    tenure_days = np.clip(rng.gamma(2.2, 260.0, n), 30, 2500).astype(int)
    monthly_billing = rng.random(n) < np.where(
        plan_idx == 0, 0.75, np.where(plan_idx == 1, 0.5, 0.2)
    )
    autopay = rng.random(n) < np.where(monthly_billing, 0.45, 0.8)
    seats = np.clip(np.round(rng.lognormal(0.1 + 0.6 * plan_idx, 0.4)), 1, 12).astype(int)
    mrr = np.array([PLAN_MRR[p] for p in plan]) * np.where(plan_idx == 0, 1, seats**0.7)
    promo_days_left = np.where(rng.random(n) < 0.22, rng.integers(1, 75, n), -1)
    promo_expiring = promo_days_left > 0

    health = rng.normal(0, 1, n)  # latent engagement, unobserved directly
    slope = 0.35 * health + rng.normal(0, 0.25, n)  # latent usage trend

    logit = (
        -1.55
        - 0.95 * health
        - 0.85 * slope
        + 0.55 * monthly_billing
        - 0.45 * autopay
        + 0.50 * promo_expiring
        - 0.20 * plan_idx
        - 0.00035 * (tenure_days - 600)
    )
    p_control = _sigmoid(logit)

    # Price sensitivity: what makes an offer land. Partly observable, partly hidden.
    price_sens = _sigmoid(
        -0.4
        + 1.2 * monthly_billing
        - 0.9 * autopay
        + 1.3 * promo_expiring
        - 0.7 * plan_idx
        + rng.normal(0, 0.6, n)
    )
    mid_risk_bump = (4.0 * p_control * (1.0 - p_control)) ** 1.5
    tau = 0.40 * price_sens * mid_risk_bump
    sleeping_dog = (plan_idx == 2) & (health > 0.3)
    tau = tau - np.where(sleeping_dog, 0.07 * (1.0 - p_control), 0.0)
    p_treated = np.clip(p_control - tau, 0.003, 0.997)
    p_control = np.clip(p_control, 0.003, 0.997)

    treated = rng.random(n) < cfg.treat_prob
    churned = rng.random(n) < np.where(treated, p_treated, p_control)
    cancel_offset = np.where(churned, rng.uniform(1, OUTCOME_WINDOW_DAYS, n), np.nan)

    # Usage events: three 30-day segments before the cutoff, then the outcome window.
    base_login = 0.35 * np.exp(0.5 * plan_idx) * np.exp(0.45 * health)
    base_ticket = 0.03 * np.exp(0.25 * plan_idx) * np.exp(-0.35 * health)
    parts: list[pd.DataFrame] = []
    for seg, lo in enumerate((-90.0, -60.0, -30.0)):
        start = np.full(n, lo)
        end = start + 30.0
        mult = np.exp(slope * (seg - 1))
        parts.append(_segment_events(rng, ids, base_login * mult, start, end, "login", cutoff))
        parts.append(_segment_events(rng, ids, base_ticket / mult, start, end, "ticket", cutoff))
    post_end = np.where(churned, cancel_offset, float(OUTCOME_WINDOW_DAYS))
    zero = np.zeros(n)
    post_mult = np.exp(slope * 1.5)
    parts.append(_segment_events(rng, ids, base_login * post_mult, zero, post_end, "login", cutoff))
    parts.append(_segment_events(rng, ids, base_ticket, zero, post_end, "ticket", cutoff))
    events = pd.concat(parts, ignore_index=True).sort_values(["customer_id", "ts"])
    events = events.reset_index(drop=True)

    customers = pd.DataFrame(
        {
            "customer_id": ids,
            "signup_date": cutoff - pd.to_timedelta(tenure_days, unit="D"),
            "plan": plan,
            "billing_cycle": np.where(monthly_billing, "monthly", "annual"),
            "autopay": autopay,
            "seats": seats,
            "mrr": np.round(mrr, 2),
            "promo_end_date": pd.to_datetime(
                np.where(
                    promo_expiring, cutoff + pd.to_timedelta(promo_days_left, unit="D"), pd.NaT
                )
            ),
        }
    )
    outreach = pd.DataFrame(
        {"customer_id": ids, "treated": treated.astype(int), "outreach_date": cutoff}
    )
    cancel_date = pd.Series(
        cutoff + pd.to_timedelta(np.where(churned, cancel_offset, 0.0), unit="D")
    ).where(churned)
    data_pull = cutoff + pd.Timedelta(days=OUTCOME_WINDOW_DAYS)
    outcomes = pd.DataFrame(
        {
            "customer_id": ids,
            "churned": churned.astype(int),
            "cancel_date": cancel_date,
            "account_status": np.where(churned, "closed", "active"),
            "final_invoice_amount": np.where(
                churned, np.round(mrr * rng.uniform(0.2, 1.0, n), 2), 0.0
            ),
            "winback_offers_sent": np.where(churned, rng.integers(1, 4, n), 0),
            "data_pull_date": data_pull,
        }
    )
    truth = pd.DataFrame(
        {
            "customer_id": ids,
            "p_control": p_control,
            "p_treated": p_treated,
            "true_uplift": p_control - p_treated,
            "persuadable_score": price_sens * mid_risk_bump,
            "sleeping_dog": sleeping_dog,
        }
    )
    return Dataset(cfg, customers, events, outreach, outcomes, truth)
