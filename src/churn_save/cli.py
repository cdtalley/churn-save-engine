"""Command line: ``churn-save run`` and ``churn-save replicate``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from churn_save.pipeline import ExperimentConfig, replicate
from churn_save.report import run_and_write, summary_markdown
from churn_save.synthetic import SimConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="churn-save", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the full experiment and write artifacts")
    run.add_argument("--out", type=Path, default=Path("docs"))
    run.add_argument("--n", type=int, default=SimConfig().n_customers, help="synthetic customers")
    run.add_argument("--seed", type=int, default=SimConfig().seed)
    run.add_argument("--budget-fraction", type=float, default=0.10)
    rep = sub.add_parser("replicate", help="repeat over independent synthetic worlds")
    rep.add_argument("--seeds", type=int, default=5, help="number of worlds")
    rep.add_argument("--n", type=int, default=SimConfig().n_customers)
    rep.add_argument("--out", type=Path, default=None, help="optional CSV path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        cfg = ExperimentConfig(
            sim=replace(SimConfig(), n_customers=args.n, seed=args.seed),
            budget_fraction=args.budget_fraction,
            seed=args.seed,
        )
        exp = run_and_write(args.out, cfg)
        print(summary_markdown(exp.results))
        print(f"artifacts written to {args.out}/")
        return 0
    base = ExperimentConfig(sim=replace(SimConfig(), n_customers=args.n))
    table = replicate(list(range(args.seeds)), base)
    print(table.round(3).to_string(index=False))
    print()
    print(table.drop(columns="seed").agg(["mean", "std"]).round(3).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    return 0
