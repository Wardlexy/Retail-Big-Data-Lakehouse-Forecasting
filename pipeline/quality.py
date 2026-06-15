from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class QualityCheck:
    name: str
    status: str
    severity: str
    detail: str


def _check(name: str, condition: bool, detail: str, severity: str = "error") -> QualityCheck:
    return QualityCheck(name=name, status="pass" if condition else "fail", severity=severity, detail=detail)


def run_quality_checks(train: pd.DataFrame, silver: pd.DataFrame, gold_store_weekly: pd.DataFrame) -> list[QualityCheck]:
    key_cols = ["Store", "Dept", "Date"]
    return [
        _check("raw_train_rows_present", len(train) > 0, f"rows={len(train)}"),
        _check("silver_rows_present", len(silver) > 0, f"rows={len(silver)}"),
        _check(
            "duplicate_sales_keys_removed",
            silver[key_cols].duplicated().sum() == 0,
            f"duplicate keys={silver[key_cols].duplicated().sum()}",
        ),
        _check(
            "weekly_sales_positive",
            (silver["Weekly_Sales"] > 0).all(),
            f"min weekly sales={silver['Weekly_Sales'].min()}",
        ),
        _check(
            "no_missing_gold_sales",
            gold_store_weekly["weekly_sales"].notna().all(),
            f"missing={gold_store_weekly['weekly_sales'].isna().sum()}",
        ),
        _check(
            "holiday_values_binary",
            set(silver["IsHoliday"].dropna().unique()).issubset({0, 1, False, True}),
            f"values={sorted(silver['IsHoliday'].dropna().unique().tolist())}",
        ),
        _check(
            "date_range_has_multiple_months",
            pd.to_datetime(silver["Date"]).dt.to_period("M").nunique() >= 6,
            f"months={pd.to_datetime(silver['Date']).dt.to_period('M').nunique()}",
            severity="warning",
        ),
    ]


def checks_to_records(checks: list[QualityCheck]) -> list[dict[str, str]]:
    return [asdict(check) for check in checks]


def has_blocking_failures(checks: list[QualityCheck]) -> bool:
    return any(check.status == "fail" and check.severity == "error" for check in checks)

