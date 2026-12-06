"""Point-in-time feature builders.

``build_features`` computes every feature *as of* a cutoff date: it only reads rows stamped on or
before the cutoff, so nothing that happens after the prediction moment can reach the model.
``build_naive_features`` is the trap most churn pipelines fall into (compute on whatever the
warehouse holds today and join the outcome table). It exists only to demonstrate the leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn_save.synthetic import PLANS, Dataset

FEATURE_COLUMNS: tuple[str, ...] = (
    "tenure_days",
    "plan_tier",
    "monthly_billing",
    "autopay",
    "seats",
    "mrr",
    "promo_days_left",
    "logins_30d",
    "logins_prev_30d",
    "logins_60_90d",
    "login_trend",
    "days_since_last_login",
    "tickets_30d",
    "tickets_90d",
)


def _static_features(customers: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = pd.DataFrame({"customer_id": customers["customer_id"].to_numpy()})
    out["tenure_days"] = (cutoff - customers["signup_date"]).dt.days.to_numpy()
    out["plan_tier"] = customers["plan"].map({p: i for i, p in enumerate(PLANS)}).to_numpy()
    out["monthly_billing"] = (customers["billing_cycle"] == "monthly").astype(int).to_numpy()
    out["autopay"] = customers["autopay"].astype(int).to_numpy()
    out["seats"] = customers["seats"].to_numpy()
    out["mrr"] = customers["mrr"].to_numpy()
    days_left = (customers["promo_end_date"] - cutoff).dt.days
    out["promo_days_left"] = days_left.fillna(-1).clip(lower=-1).astype(int).to_numpy()
    return out


def _window_counts(
    events: pd.DataFrame, ids: pd.Index, kind: str, lo: pd.Timestamp, hi: pd.Timestamp
) -> pd.Series:
    """Count ``kind`` events with ``lo < ts <= hi`` per customer."""
    sel = events[(events["kind"] == kind) & (events["ts"] > lo) & (events["ts"] <= hi)]
    return sel.groupby("customer_id").size().reindex(ids, fill_value=0)


def build_features(data: Dataset, cutoff: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Features as of ``cutoff`` (default: the dataset's cutoff). Uses only ts <= cutoff."""
    asof = pd.Timestamp(cutoff) if cutoff is not None else data.cutoff
    customers = data.customers[data.customers["signup_date"] <= asof]
    ev = data.events[data.events["ts"] <= asof]  # the point-in-time filter
    feats = _static_features(customers, asof).set_index("customer_id")
    ids = feats.index
    day = pd.Timedelta(days=1)
    feats["logins_30d"] = _window_counts(ev, ids, "login", asof - 30 * day, asof)
    feats["logins_prev_30d"] = _window_counts(ev, ids, "login", asof - 60 * day, asof - 30 * day)
    feats["logins_60_90d"] = _window_counts(ev, ids, "login", asof - 90 * day, asof - 60 * day)
    feats["login_trend"] = (feats["logins_30d"] - feats["logins_60_90d"]) / (
        feats["logins_30d"] + feats["logins_60_90d"] + 1.0
    )
    last = ev[ev["kind"] == "login"].groupby("customer_id")["ts"].max().reindex(ids)
    feats["days_since_last_login"] = ((asof - last).dt.days).fillna(999).astype(int)
    feats["tickets_30d"] = _window_counts(ev, ids, "ticket", asof - 30 * day, asof)
    feats["tickets_90d"] = _window_counts(ev, ids, "ticket", asof - 90 * day, asof)
    return feats[list(FEATURE_COLUMNS)].reset_index()


def build_naive_features(data: Dataset) -> pd.DataFrame:
    """The leaky version: computed at data-pull time, joined to the outcome table.

    Never use this for modeling. It carries post-outcome fields (``account_status``,
    ``cancel_date``, ``final_invoice_amount``, ``winback_offers_sent``) and recency measured
    after the outcome window closed.
    """
    pull = data.outcomes["data_pull_date"].iloc[0]
    feats = build_features(data)
    login_ts = data.events[data.events["kind"] == "login"]
    last = login_ts.groupby("customer_id")["ts"].max().reindex(feats["customer_id"])
    feats["days_since_last_login"] = ((pull - last).dt.days).fillna(999).astype(int).to_numpy()
    cols = ["customer_id", "account_status", "cancel_date", "final_invoice_amount",
            "winback_offers_sent"]  # fmt: skip
    return feats.merge(data.outcomes[cols], on="customer_id")


def labelled_frame(data: Dataset, cutoff: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Point-in-time features joined to treatment, outcome and ground truth for evaluation."""
    feats = build_features(data, cutoff)
    out = feats.merge(data.outreach[["customer_id", "treated"]], on="customer_id")
    out = out.merge(data.outcomes[["customer_id", "churned"]], on="customer_id")
    out = out.merge(data.truth[["customer_id", "p_control", "p_treated", "true_uplift"]],
                    on="customer_id")  # fmt: skip
    out["annual_value"] = out["mrr"].to_numpy() * 12.0
    return out.reset_index(drop=True)


def assert_finite(frame: pd.DataFrame, cols: list[str] | None = None) -> None:
    cols = cols or list(FEATURE_COLUMNS)
    bad = ~np.isfinite(frame[cols].to_numpy(dtype=float)).all(axis=0)
    if bad.any():
        raise ValueError(f"non-finite values in {[c for c, b in zip(cols, bad, strict=True) if b]}")
