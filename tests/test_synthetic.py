from __future__ import annotations

import pandas as pd

from churn_save.synthetic import SimConfig, generate_dataset


def test_generation_is_deterministic() -> None:
    a = generate_dataset(SimConfig(n_customers=400, seed=1))
    b = generate_dataset(SimConfig(n_customers=400, seed=1))
    pd.testing.assert_frame_equal(a.outcomes, b.outcomes)
    pd.testing.assert_frame_equal(a.events, b.events)


def test_different_seeds_differ() -> None:
    a = generate_dataset(SimConfig(n_customers=400, seed=1))
    b = generate_dataset(SimConfig(n_customers=400, seed=2))
    assert not a.outcomes["churned"].equals(b.outcomes["churned"])


def test_table_shapes_and_keys(small_data) -> None:
    n = small_data.config.n_customers
    for t in (small_data.customers, small_data.outreach, small_data.outcomes, small_data.truth):
        assert len(t) == n
        assert t["customer_id"].is_unique
    assert set(small_data.events["kind"]) == {"login", "ticket"}


def test_treatment_is_randomized_independent_of_covariates(small_data) -> None:
    treated = small_data.outreach["treated"].to_numpy()
    assert abs(treated.mean() - 0.5) < 0.03
    # randomized: baseline risk is balanced across arms
    p0 = small_data.truth["p_control"].to_numpy()
    assert abs(p0[treated == 1].mean() - p0[treated == 0].mean()) < 0.02


def test_outreach_reduces_churn_on_average(small_data) -> None:
    out = small_data.outcomes.merge(small_data.outreach, on="customer_id")
    rates = out.groupby("treated")["churned"].mean()
    assert rates[1] < rates[0]


def test_response_is_heterogeneous_with_sleeping_dogs(small_data) -> None:
    tau = small_data.truth["true_uplift"].to_numpy()
    assert tau.std() > 0.05
    assert (tau < 0).any()  # some customers are hurt by outreach
    assert tau.max() > 0.2
    dogs = small_data.truth["sleeping_dog"].to_numpy()
    assert dogs.any()
    assert tau[dogs].mean() < tau[~dogs].mean()


def test_response_peaks_at_mid_risk_and_vanishes_at_both_ends(small_data) -> None:
    p0 = small_data.truth["p_control"].to_numpy()
    tau = small_data.truth["true_uplift"].to_numpy()
    sure_things = tau[p0 < 0.1].mean()
    mid = tau[(p0 >= 0.3) & (p0 < 0.7)].mean()
    lost_causes = tau[p0 >= 0.85].mean()
    assert sure_things < 0.02
    assert mid > 0.12
    assert lost_causes < mid / 2


def test_churners_stop_generating_events_after_cancel(small_data) -> None:
    out = small_data.outcomes.set_index("customer_id")
    ev = small_data.events
    cancel = ev["customer_id"].map(out["cancel_date"])
    after = ev["ts"] > cancel
    assert not after.fillna(False).any()


def test_cancel_dates_fall_inside_outcome_window(small_data) -> None:
    c = small_data.outcomes["cancel_date"].dropna()
    assert (c > small_data.cutoff).all()
    assert (c <= small_data.cutoff + pd.Timedelta(days=90)).all()
