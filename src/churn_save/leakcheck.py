"""Leakage gate built on leakage-audit (github.com/cdtalley/leakage-audit)."""

from __future__ import annotations

import pandas as pd
from leakage_audit import AuditConfig, AuditReport, Severity, audit


class LeakageError(RuntimeError):
    """Raised when the audit finds high-severity leakage in a feature table."""

    def __init__(self, report: AuditReport) -> None:
        cols = ", ".join(report.flagged_columns(Severity.HIGH))
        super().__init__(f"high-severity leakage in: {cols}")
        self.report = report


def audit_features(
    frame: pd.DataFrame,
    target: str,
    cutoff: str | pd.Timestamp,
    exclude: tuple[str, ...] = ("customer_id",),
) -> AuditReport:
    """Run leakage-audit on ``frame`` (feature columns plus ``target``) against the cutoff."""
    cols = [c for c in frame.columns if c not in exclude]
    return audit(frame[cols], AuditConfig(target=target, cutoff=cutoff))


def assert_no_leakage(
    frame: pd.DataFrame,
    target: str,
    cutoff: str | pd.Timestamp,
    exclude: tuple[str, ...] = ("customer_id",),
) -> AuditReport:
    """Return the audit report, or raise :class:`LeakageError` on any high-severity finding."""
    report = audit_features(frame, target, cutoff, exclude)
    if report.flagged_columns(Severity.HIGH):
        raise LeakageError(report)
    return report
