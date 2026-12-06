from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from churn_save.features import (
    FEATURE_COLUMNS,
    assert_finite,
    build_features,
    build_naive_features,
    labelled_frame,
)
from churn_save.leakcheck import LeakageError, assert_no_leakage, audit_features


def test_feature_columns_present_and_finite(small_data) -> None:
    f = build_features(small_data)
    assert list(f.columns) == ["customer_id", *FEATURE_COLUMNS]
    assert_finite(f)
    assert len(f) == len(small_data.customers)


def test_features_ignore_everything_after_the_cutoff(small_data) -> None:
    """The point-in-time guarantee: deleting all post-cutoff rows changes nothing."""
    base = build_features(small_data)
    trimmed_events = small_data.events[small_data.events["ts"] <= small_data.cutoff]
    trimmed = dataclasses.replace(small_data, events=trimmed_events)
    pd.testing.assert_frame_equal(base, build_features(trimmed))


def test_outcome_tables_cannot_change_features(small_data) -> None:
    base = build_features(small_data)
    scrambled = small_data.outcomes.copy()
    scrambled["churned"] = 1 - scrambled["churned"]
    scrambled["cancel_date"] = pd.NaT
    other = dataclasses.replace(small_data, outcomes=scrambled)
    pd.testing.assert_frame_equal(base, build_features(other))


def test_earlier_cutoff_uses_less_history(small_data) -> None:
    early = pd.Timestamp("2025-05-15")
    f_early = build_features(small_data, early)
    f_late = build_features(small_data)
    both = f_early.merge(f_late, on="customer_id", suffixes=("_e", "_l"))
    assert (both["tenure_days_e"] <= both["tenure_days_l"]).all()
    assert both["tenure_days_e"].mean() < both["tenure_days_l"].mean()


def test_customers_who_signed_up_after_cutoff_are_excluded(small_data) -> None:
    f = build_features(small_data, "2023-01-01")
    assert len(f) < len(small_data.customers)
    assert (f["tenure_days"] >= 0).all()


def test_days_since_last_login_is_measured_at_cutoff(small_data) -> None:
    f = build_features(small_data)
    assert f["days_since_last_login"].max() <= 90 or f["days_since_last_login"].max() == 999
    assert (f["days_since_last_login"] >= 0).all()


def test_labelled_frame_has_labels_and_value(small_frame) -> None:
    assert {"treated", "churned", "true_uplift", "annual_value"} <= set(small_frame.columns)
    assert (small_frame["annual_value"] > 0).all()


def test_pit_features_pass_the_leakage_audit(small_data, small_frame) -> None:
    table = small_frame[[*FEATURE_COLUMNS, "churned"]]
    report = assert_no_leakage(table, "churned", small_data.cutoff)
    assert report.flagged_columns() == []
    assert max(report.feature_auc.values()) < 0.85


def test_naive_features_are_flagged_by_leakage_audit(small_data) -> None:
    naive = build_naive_features(small_data).merge(
        small_data.outcomes[["customer_id", "churned"]], on="customer_id"
    )
    report = audit_features(naive, "churned", small_data.cutoff)
    flagged = set(report.flagged_columns())
    assert {
        "account_status",
        "cancel_date",
        "final_invoice_amount",
        "winback_offers_sent",
    } <= flagged
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(naive, "churned", small_data.cutoff)
    assert "cancel_date" in str(exc.value)


def test_naive_recency_is_measured_after_the_outcome(small_data) -> None:
    naive = build_naive_features(small_data).merge(
        small_data.outcomes[["customer_id", "churned"]], on="customer_id"
    )
    pit = labelled_frame(small_data)
    assert naive["days_since_last_login"].mean() > pit["days_since_last_login"].mean()
