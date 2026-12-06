"""Write the experiment's artifacts (results.json, charts, markdown summary) to a folder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from churn_save.pipeline import Experiment, ExperimentConfig, run_experiment
from churn_save.plots import plot_calibration, plot_leakage, plot_policy_sweep, plot_qini


def money(x: float) -> str:
    return f"${x:,.0f}"


def summary_markdown(r: dict[str, Any]) -> str:
    p, u, c, lk = r["policy"], r["uplift"], r["churn_model"], r["leakage"]
    chosen = u["selected_on_validation"]
    up, rk, orc = p["uplift_policy"], p["risk_ranking_policy"], p["oracle_policy"]
    d, di = p["net_diff_uplift_minus_risk_dr"], p["net_diff_uplift_minus_risk_ipw"]
    lines = [
        "# churn-save-engine results (synthetic data)",
        "",
        f"{r['config']['n_customers']:,} synthetic customers, seed {r['config']['seed']}.",
        "",
        "## Leakage gate",
        f"- Naive table holdout AUC {lk['naive_auc']:.3f}; flagged: "
        + ", ".join(f"`{x}`" for x in lk["naive_flagged_columns"]),
        f"- Point-in-time table holdout AUC {lk['pit_auc']:.3f}; "
        f"high-severity findings {lk['pit_high_findings']}",
        "",
        "## Churn model (untreated test customers)",
        "| model | AUC | Brier | ECE |",
        "|---|---:|---:|---:|",
        f"| uncalibrated | {c['uncalibrated']['auc']:.3f} | {c['uncalibrated']['brier']:.4f} "
        f"| {c['uncalibrated']['ece']:.4f} |",
        f"| isotonic calibrated | {c['calibrated']['auc']:.3f} | {c['calibrated']['brier']:.4f} "
        f"| {c['calibrated']['ece']:.4f} |",
        "",
        f"## Uplift (selected on validation: {chosen})",
        "| ranking | AUUC | Qini coefficient |",
        "|---|---:|---:|",
    ]
    for k, v in u["test"].items():
        lines.append(f"| {k} | {v['auuc']:.1f} | {v['qini_coefficient']:.1f} |")
    lines += [
        "",
        f"## Policy (budget {money(p['budget'])}, {money(p['cost_per_contact'])} per contact)",
        "| policy | contacts | spend | net, doubly robust | net, IPW | expected net (truth) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, e in (("uplift", up), ("risk ranking", rk), ("oracle", orc)):
        lines.append(
            f"| {name} | {e['contacts']} | {money(e['spend'])} "
            f"| {money(e['net_incremental_revenue_dr'])} | {money(e['net_incremental_revenue'])} "
            f"| {money(e['expected_net_incremental_revenue'])} |"
        )
    lines += [
        "",
        f"Net difference, uplift minus risk, doubly robust: {money(d['diff'])} "
        f"(95% bootstrap CI {money(d['ci_low'])} to {money(d['ci_high'])})",
        f"Net difference, uplift minus risk, IPW: {money(di['diff'])} "
        f"(95% bootstrap CI {money(di['ci_low'])} to {money(di['ci_high'])})",
    ]
    return "\n".join(lines) + "\n"


def write_artifacts(exp: Experiment, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results = dict(exp.results)
    results["leakage"] = {
        k: v for k, v in results["leakage"].items() if k != "naive_report_markdown"
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "summary.md").write_text(summary_markdown(results))
    (out / "leakage_report.md").write_text(exp.results["leakage"]["naive_report_markdown"])
    plot_leakage(exp, out / "leakage_auc.png")
    plot_calibration(exp, out / "calibration.png")
    plot_qini(exp, out / "qini.png")
    plot_policy_sweep(exp, out / "policy_sweep.png")


def run_and_write(out: Path, cfg: ExperimentConfig | None = None) -> Experiment:
    exp = run_experiment(cfg)
    write_artifacts(exp, out)
    return exp
