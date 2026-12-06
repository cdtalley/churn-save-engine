"""End-to-end experiment: data -> leakage gate -> churn model -> uplift -> policy."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from churn_save.features import FEATURE_COLUMNS, build_naive_features, labelled_frame
from churn_save.leakcheck import assert_no_leakage, audit_features
from churn_save.models import (
    ChurnModel,
    UpliftModel,
    auuc,
    calibration_table,
    churn_metrics,
    qini_coefficient,
    qini_curve,
)
from churn_save.policy import (
    Economics,
    dr_unit_scores,
    evaluate_policy,
    ipw_unit_scores,
    paired_bootstrap_diff,
    risk_policy,
    uplift_policy,
)
from churn_save.synthetic import Dataset, SimConfig, generate_dataset


@dataclass(frozen=True)
class ExperimentConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    budget_fraction: float = 0.10  # of the test base, as a share of customers contactable
    cost_per_contact: float = 150.0
    test_size: float = 0.30
    valid_size: float = 0.15
    seed: int = 42


@dataclass
class Experiment:
    """Results plus the arrays the plots need."""

    results: dict[str, Any]
    test: pd.DataFrame
    scores: dict[str, np.ndarray]
    curves: dict[str, pd.DataFrame]
    calibration: dict[str, pd.DataFrame]
    sweep: pd.DataFrame


def split_frame(
    frame: pd.DataFrame, test_size: float, valid_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strat = frame["treated"].astype(str) + frame["churned"].astype(str)
    rest, test = train_test_split(frame, test_size=test_size, random_state=seed, stratify=strat)
    strat_rest = strat.loc[rest.index]
    rel = valid_size / (1.0 - test_size)
    train, valid = train_test_split(rest, test_size=rel, random_state=seed, stratify=strat_rest)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def _ate(frame: pd.DataFrame) -> dict[str, float]:
    t = frame[frame["treated"] == 1]["churned"].to_numpy(dtype=float)
    c = frame[frame["treated"] == 0]["churned"].to_numpy(dtype=float)
    diff = c.mean() - t.mean()
    se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    return {
        "churn_control": float(c.mean()),
        "churn_treated": float(t.mean()),
        "churn_reduction": float(diff),
        "ci_low": float(diff - 1.96 * se),
        "ci_high": float(diff + 1.96 * se),
    }


def leakage_demo(data: Dataset, split_seed: int, test_size: float) -> dict[str, Any]:
    """Same booster, same split: naive feature table vs the point-in-time table."""
    naive = build_naive_features(data).merge(
        data.outcomes[["customer_id", "churned"]], on="customer_id"
    )
    pit = labelled_frame(data)
    naive_report = audit_features(naive, "churned", data.cutoff)
    pit_report = audit_features(pit[[*FEATURE_COLUMNS, "churned"]], "churned", data.cutoff)

    def holdout_auc(df: pd.DataFrame, cols: list[str]) -> float:
        x = df[cols].copy()
        for c in x.columns:
            if pd.api.types.is_datetime64_any_dtype(x[c]):
                x[c] = (x[c] - data.cutoff).dt.days.fillna(-1)
            elif not pd.api.types.is_numeric_dtype(x[c]):
                x[c] = pd.factorize(x[c])[0]
        xtr, xte, ytr, yte = train_test_split(
            x, df["churned"], test_size=test_size, random_state=split_seed, stratify=df["churned"]
        )
        m = HistGradientBoostingClassifier(random_state=0).fit(xtr, ytr)
        return float(roc_auc_score(yte, m.predict_proba(xte)[:, 1]))

    naive_cols = [c for c in naive.columns if c not in {"customer_id", "churned"}]
    flagged = naive_report.flagged_columns()
    return {
        "naive_auc": holdout_auc(naive, naive_cols),
        "naive_flagged_columns": flagged,
        "naive_high_findings": len([f for f in naive_report.findings if int(f.severity) >= 3]),
        "pit_auc": holdout_auc(pit, list(FEATURE_COLUMNS)),
        "pit_high_findings": len(pit_report.flagged_columns()),
        "naive_report_markdown": naive_report.to_markdown(),
    }


def run_experiment(cfg: ExperimentConfig | None = None) -> Experiment:
    cfg = cfg or ExperimentConfig()
    data = generate_dataset(cfg.sim)
    frame = labelled_frame(data)
    # Gate: stop the pipeline if the feature table trips the leakage audit.
    assert_no_leakage(frame[[*FEATURE_COLUMNS, "churned"]], "churned", data.cutoff)
    train, valid, test = split_frame(frame, cfg.test_size, cfg.valid_size, cfg.seed)
    feats = list(FEATURE_COLUMNS)
    prop = cfg.sim.treat_prob

    # ---- churn risk (baseline, untreated customers only) ----
    ctrl_train = train[train["treated"] == 0]
    ctrl_test = test[test["treated"] == 0]
    raw = ChurnModel(calibration=None, seed=cfg.seed).fit(
        ctrl_train[feats], ctrl_train["churned"].to_numpy()
    )
    cal = ChurnModel(calibration="isotonic", seed=cfg.seed).fit(
        ctrl_train[feats], ctrl_train["churned"].to_numpy()
    )
    y_ctrl = ctrl_test["churned"].to_numpy()
    p_raw_ctrl = raw.predict_proba(ctrl_test[feats])
    p_cal_ctrl = cal.predict_proba(ctrl_test[feats])
    churn_results = {
        "evaluated_on": "untreated test customers",
        "n_eval": len(ctrl_test),
        "uncalibrated": churn_metrics(y_ctrl, p_raw_ctrl),
        "calibrated": churn_metrics(y_ctrl, p_cal_ctrl),
        "oracle_auc": float(roc_auc_score(y_ctrl, ctrl_test["p_control"])),
    }

    # ---- uplift learners; pick on the validation split ----
    models = {
        "t_learner": UpliftModel("t", prop, cfg.seed),
        "x_learner": UpliftModel("x", prop, cfg.seed),
    }
    for m in models.values():
        m.fit(train[feats], train["treated"].to_numpy(), train["churned"].to_numpy())

    def qcoef(df: pd.DataFrame, score: np.ndarray) -> float:
        curve = qini_curve(score, df["treated"].to_numpy(), df["churned"].to_numpy())
        return qini_coefficient(curve)

    valid_q = {k: qcoef(valid, m.predict(valid[feats])) for k, m in models.items()}
    chosen = max(valid_q, key=lambda k: valid_q[k])

    p_risk = cal.predict_proba(test[feats])
    scores: dict[str, np.ndarray] = {k: m.predict(test[feats]) for k, m in models.items()}
    scores["churn_risk"] = p_risk
    scores["oracle"] = test["true_uplift"].to_numpy()
    scores["random"] = np.random.default_rng(cfg.seed).random(len(test))
    curves = {
        k: qini_curve(s, test["treated"].to_numpy(), test["churned"].to_numpy())
        for k, s in scores.items()
    }
    uplift_results = {
        "selected_on_validation": chosen,
        "validation_qini_coefficient": valid_q,
        "test": {
            k: {
                "auuc": auuc(c),
                "qini_coefficient": qini_coefficient(c),
                **(
                    {"corr_with_true_uplift": float(np.corrcoef(scores[k], scores["oracle"])[0, 1])}
                    if k in models or k == "churn_risk"
                    else {}
                ),
            }
            for k, c in curves.items()
        },
    }

    # ---- policy ----
    budget = cfg.budget_fraction * len(test) * cfg.cost_per_contact
    econ = Economics(cfg.cost_per_contact, budget)
    value = test["annual_value"].to_numpy()
    mask_up = uplift_policy(scores[chosen], value, econ)
    mask_risk = risk_policy(p_risk, econ)
    mask_or = uplift_policy(scores["oracle"], value, econ)
    # Doubly robust evaluation scores: outcome models come from the train split only.
    churn_c, churn_t = models[chosen].predict_churn_arms(test[feats])
    dr = dr_unit_scores(test, prop, churn_c, churn_t)
    ipw = ipw_unit_scores(test, prop)
    policy = {
        "budget": float(budget),
        "cost_per_contact": cfg.cost_per_contact,
        "uplift_policy": evaluate_policy(test, mask_up, econ, prop, dr),
        "risk_ranking_policy": evaluate_policy(test, mask_risk, econ, prop, dr),
        "oracle_policy": evaluate_policy(test, mask_or, econ, prop, dr),
        "net_diff_uplift_minus_risk_dr": paired_bootstrap_diff(
            dr, mask_up, mask_risk, econ, seed=cfg.seed
        ),
        "net_diff_uplift_minus_risk_ipw": paired_bootstrap_diff(
            ipw, mask_up, mask_risk, econ, seed=cfg.seed
        ),
        "overlap_contacts": int((mask_up & mask_risk).sum()),
    }

    sweep_rows = []
    for frac in np.round(np.arange(0.02, 0.31, 0.02), 2):
        e = Economics(cfg.cost_per_contact, frac * len(test) * cfg.cost_per_contact)
        for name, mask in (
            ("uplift policy", uplift_policy(scores[chosen], value, e)),
            ("risk ranking", risk_policy(p_risk, e)),
        ):
            ev = evaluate_policy(test, mask, e, prop, dr)
            sweep_rows.append(
                {"budget_fraction": float(frac), "policy": name, "contacts": ev["contacts"],
                 "net": ev["net_incremental_revenue_dr"],
                 "expected_net": ev["expected_net_incremental_revenue"]}
            )  # fmt: skip

    band = pd.cut(
        test["p_control"], [0, 0.1, 0.3, 0.5, 0.7, 0.85, 1.0], include_lowest=True
    ).astype(str)
    by_band = test.groupby(band, sort=False).agg(
        customers=("true_uplift", "size"), true_uplift=("true_uplift", "mean")
    )
    by_band = by_band.sort_index(key=lambda i: [float(x.split(",")[0][1:]) for x in i])
    results: dict[str, Any] = {
        "synthetic": True,
        "true_uplift_by_baseline_risk": {
            k: {"customers": int(v["customers"]), "true_uplift": float(v["true_uplift"])}
            for k, v in by_band.iterrows()
        },
        "config": {
            "n_customers": cfg.sim.n_customers,
            "seed": cfg.sim.seed,
            "cutoff": cfg.sim.cutoff,
            "treat_prob": cfg.sim.treat_prob,
            "cost_per_contact": cfg.cost_per_contact,
            "budget_fraction": cfg.budget_fraction,
            "split": {"train": len(train), "valid": len(valid), "test": len(test)},
        },
        "pilot": _ate(frame),
        "leakage": leakage_demo(data, cfg.seed, cfg.test_size),
        "churn_model": churn_results,
        "uplift": uplift_results,
        "policy": policy,
    }
    calibration = {
        "uncalibrated": calibration_table(y_ctrl, p_raw_ctrl),
        "calibrated": calibration_table(y_ctrl, p_cal_ctrl),
    }
    return Experiment(results, test, scores, curves, calibration, pd.DataFrame(sweep_rows))


def replicate(seeds: list[int], base: ExperimentConfig | None = None) -> pd.DataFrame:
    """Re-run the whole experiment on independent synthetic worlds (different data seeds).

    One draw of the randomized pilot is noisy because retained revenue is heavy-tailed, so the
    headline comparison is also reported as a mean and spread over several worlds.
    """
    base = base or ExperimentConfig()
    rows = []
    for s in seeds:
        cfg = ExperimentConfig(
            sim=replace(base.sim, seed=s),
            budget_fraction=base.budget_fraction,
            cost_per_contact=base.cost_per_contact,
            test_size=base.test_size,
            valid_size=base.valid_size,
            seed=s,
        )
        r = run_experiment(cfg).results
        up, rk = r["policy"]["uplift_policy"], r["policy"]["risk_ranking_policy"]
        chosen = r["uplift"]["selected_on_validation"]
        rows.append(
            {
                "seed": s,
                "auc": r["churn_model"]["calibrated"]["auc"],
                "brier": r["churn_model"]["calibrated"]["brier"],
                "qini_uplift": r["uplift"]["test"][chosen]["qini_coefficient"],
                "qini_risk": r["uplift"]["test"]["churn_risk"]["qini_coefficient"],
                "net_uplift": up["net_incremental_revenue_dr"],
                "net_risk": rk["net_incremental_revenue_dr"],
                "net_uplift_ipw": up["net_incremental_revenue"],
                "net_risk_ipw": rk["net_incremental_revenue"],
                "expected_net_uplift": up["expected_net_incremental_revenue"],
                "expected_net_risk": rk["expected_net_incremental_revenue"],
            }
        )
    return pd.DataFrame(rows)
