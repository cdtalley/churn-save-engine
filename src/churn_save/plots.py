"""Matplotlib charts for the README and demo page (dark theme to match the site)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from churn_save.pipeline import Experiment

BG = "#0a0f1a"
FG = "#e9eef8"
MUTED = "#98a3ba"
GRID = "#1a2236"
TEAL = "#6cc59a"
ACCENT = "#6d9bff"
ORANGE = "#e0707a"
GREY = "#98a3ba"


def _style(ax: plt.Axes) -> None:
    fig = ax.figure
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(FG)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.85)


def _legend(ax: plt.Axes, **kwargs) -> None:
    leg = ax.legend(**kwargs)
    frame = leg.get_frame()
    frame.set_facecolor(BG)
    frame.set_edgecolor(GRID)
    for text in leg.get_texts():
        text.set_color(FG)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_leakage(exp: Experiment, path: Path) -> None:
    lk = exp.results["leakage"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    _style(ax)
    bars = ax.bar(
        ["naive features\n(joined at data-pull)", "point-in-time\nfeatures"],
        [lk["naive_auc"], lk["pit_auc"]],
        color=[ORANGE, TEAL],
    )
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.01,
            f"{b.get_height():.3f}",
            ha="center",
            fontweight="bold",
            color=FG,
        )
    ax.set_ylim(0.5, 1.08)
    ax.set_ylabel("holdout AUC (same model, same split)")
    ax.set_title("The 1.000 AUC is the leak, not the model")
    _save(fig, path)


def plot_calibration(exp: Experiment, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _style(ax)
    ax.plot([0, 0.7], [0, 0.7], "--", color=GREY, label="perfect")
    for name, color in (("uncalibrated", ORANGE), ("calibrated", TEAL)):
        t = exp.calibration[name]
        ax.plot(t["mean_pred"], t["observed"], "o-", color=color, label=name)
    ax.set_xlabel("predicted churn probability")
    ax.set_ylabel("observed churn rate (untreated customers)")
    ax.set_title("Calibration, held-out test")
    _legend(ax)
    _save(fig, path)


def plot_qini(exp: Experiment, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    _style(ax)
    style = {
        "oracle": ("oracle (uses ground truth)", GREY, "--"),
        "x_learner": ("X-learner", TEAL, "-"),
        "t_learner": ("T-learner", ACCENT, "-"),
        "churn_risk": ("rank by churn risk", ORANGE, "-"),
        "random": ("random", "#5a6478", ":"),
    }
    for key, (label, color, ls) in style.items():
        c = exp.curves[key]
        ax.plot(c["fraction"], c["qini"], ls, color=color, label=label, lw=2)
    ax.set_xlabel("fraction of customers contacted (ranked by score)")
    ax.set_ylabel("incremental retained customers")
    ax.set_title("Qini curves, held-out randomized test")
    _legend(ax, loc="upper left", fontsize=8)
    _save(fig, path)


def plot_policy_sweep(exp: Experiment, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    _style(ax)
    for name, color in (("uplift policy", TEAL), ("risk ranking", ORANGE)):
        s = exp.sweep[exp.sweep["policy"] == name]
        ax.plot(s["budget_fraction"] * 100, s["expected_net"] / 1000, "o-", color=color, label=name)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("budget (% of customers contactable)")
    ax.set_ylabel("expected net incremental revenue ($k)")
    ax.set_title(
        "Same budget, different targeting\n(expected value from the synthetic ground truth)"
    )
    _legend(ax)
    _save(fig, path)
