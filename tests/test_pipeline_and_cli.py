from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from churn_save.cli import main
from churn_save.pipeline import ExperimentConfig, replicate, run_experiment, split_frame
from churn_save.report import summary_markdown
from churn_save.synthetic import SimConfig

CFG = ExperimentConfig(sim=SimConfig(n_customers=4000, seed=5), seed=5)


@pytest.fixture(scope="module")
def experiment():
    return run_experiment(CFG)


def test_split_is_disjoint_and_stratified(small_frame) -> None:
    tr, va, te = split_frame(small_frame, 0.3, 0.15, 0)
    ids = [set(x["customer_id"]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(tr) + len(va) + len(te) == len(small_frame)
    assert abs(te["churned"].mean() - small_frame["churned"].mean()) < 0.01


def test_experiment_reports_every_headline_metric(experiment) -> None:
    r = experiment.results
    assert r["synthetic"] is True
    for k in ("auc", "brier", "ece"):
        assert k in r["churn_model"]["calibrated"]
    assert r["uplift"]["selected_on_validation"] in {"t_learner", "x_learner"}
    for k in ("auuc", "qini_coefficient"):
        assert k in r["uplift"]["test"]["x_learner"]
    for k in ("uplift_policy", "risk_ranking_policy", "oracle_policy"):
        assert r["policy"][k]["spend"] <= r["policy"]["budget"] + 1e-9


def test_leakage_gate_story_holds(experiment) -> None:
    lk = experiment.results["leakage"]
    assert lk["naive_auc"] > 0.99
    assert lk["pit_auc"] < 0.9
    assert lk["pit_high_findings"] == 0
    assert "cancel_date" in lk["naive_flagged_columns"]


def test_models_beat_trivial_baselines(experiment) -> None:
    r = experiment.results
    assert r["churn_model"]["calibrated"]["auc"] > 0.65
    t = r["uplift"]["test"]
    assert t["x_learner"]["qini_coefficient"] > t["random"]["qini_coefficient"]
    assert t["oracle"]["qini_coefficient"] >= t["x_learner"]["qini_coefficient"]


def test_uplift_policy_beats_risk_ranking_in_expected_value(experiment) -> None:
    p = experiment.results["policy"]
    assert (
        p["uplift_policy"]["expected_net_incremental_revenue"]
        > p["risk_ranking_policy"]["expected_net_incremental_revenue"]
    )
    assert (
        p["oracle_policy"]["expected_net_incremental_revenue"]
        >= (p["uplift_policy"]["expected_net_incremental_revenue"])
    )


def test_dr_and_ipw_estimates_are_reported_with_intervals(experiment) -> None:
    p = experiment.results["policy"]
    for k in ("net_diff_uplift_minus_risk_dr", "net_diff_uplift_minus_risk_ipw"):
        d = p[k]
        assert d["ci_low"] <= d["ci_high"]
    assert "net_incremental_revenue_dr" in p["uplift_policy"]
    dr_width = (
        p["net_diff_uplift_minus_risk_dr"]["ci_high"] - p["net_diff_uplift_minus_risk_dr"]["ci_low"]
    )
    ipw_width = (
        p["net_diff_uplift_minus_risk_ipw"]["ci_high"]
        - p["net_diff_uplift_minus_risk_ipw"]["ci_low"]
    )
    assert dr_width < ipw_width


def test_sweep_covers_both_policies(experiment) -> None:
    assert set(experiment.sweep["policy"]) == {"uplift policy", "risk ranking"}
    assert experiment.sweep["budget_fraction"].nunique() == 15


def test_summary_markdown_mentions_key_sections(experiment) -> None:
    md = summary_markdown(experiment.results)
    for s in ("Leakage gate", "Churn model", "Uplift", "Policy"):
        assert s in md


def test_cli_run_writes_artifacts(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    code = main(["run", "--out", str(out), "--n", "3000", "--seed", "3"])
    assert code == 0
    data = json.loads((out / "results.json").read_text())
    assert data["synthetic"] is True and "naive_report_markdown" not in data["leakage"]
    for name in ("summary.md", "leakage_report.md", "leakage_auc.png", "calibration.png",
                 "qini.png", "policy_sweep.png"):  # fmt: skip
        assert (out / name).stat().st_size > 0


def test_replicate_returns_one_row_per_seed() -> None:
    base = replace(CFG, sim=SimConfig(n_customers=2500))
    table = replicate([0, 1], base)
    assert list(table["seed"]) == [0, 1]
    assert {"auc", "net_uplift", "net_risk", "net_uplift_ipw", "expected_net_uplift"} <= set(
        table.columns
    )
