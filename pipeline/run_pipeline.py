from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

import pandas as pd

from .config import load_config
from .generate_sample_data import generate_walmart_style_data
from .io import read_csv, write_dataset
from .model import train_forecast_model
from .quality import checks_to_records, has_blocking_failures, run_quality_checks
from .transform import build_gold_marts, build_silver_sales


def run_pipeline() -> dict[str, object]:
    config = load_config()
    for directory in [config.source_dir, config.bronze_dir, config.silver_dir, config.gold_dir, config.reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    source_paths = {
        "train": config.source_dir / "train.csv",
        "features": config.source_dir / "features.csv",
        "stores": config.source_dir / "stores.csv",
    }
    if not all(path.exists() for path in source_paths.values()):
        source_paths = generate_walmart_style_data(config.source_dir)

    train = read_csv(source_paths["train"])
    features = read_csv(source_paths["features"])
    stores = read_csv(source_paths["stores"])

    bronze_outputs = {}
    for name, path in source_paths.items():
        destination = config.bronze_dir / f"{name}.csv"
        shutil.copyfile(path, destination)
        bronze_outputs[name] = str(destination)

    silver = build_silver_sales(train, features, stores)
    forecast, metrics = train_forecast_model(silver, config.reports_dir)
    gold_marts = build_gold_marts(silver, forecast)

    silver_path = write_dataset(silver, config.silver_dir / "silver_sales")
    gold_outputs = {name: str(write_dataset(df, config.gold_dir / name)) for name, df in gold_marts.items()}

    checks = run_quality_checks(train, silver, gold_marts["gold_store_weekly_sales"])
    quality_report = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": checks_to_records(checks),
    }
    (config.reports_dir / "quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    summary = {
        "run_timestamp_utc": quality_report["run_timestamp_utc"],
        "raw_train_rows": int(len(train)),
        "silver_rows": int(len(silver)),
        "forecast_rows": int(len(forecast)),
        "model_metrics": metrics,
        "silver_output": str(silver_path),
        "gold_outputs": gold_outputs,
        "quality_checks_passed": sum(check.status == "pass" for check in checks),
        "quality_checks_failed": sum(check.status == "fail" for check in checks),
    }
    (config.reports_dir / "pipeline_summary.md").write_text(_summary_markdown(summary, checks), encoding="utf-8")

    if has_blocking_failures(checks):
        failed = ", ".join(check.name for check in checks if check.status == "fail" and check.severity == "error")
        raise RuntimeError(f"Blocking data quality failures: {failed}")

    return summary


def _summary_markdown(summary: dict[str, object], checks: list[object]) -> str:
    metrics = summary["model_metrics"]
    lines = [
        "# Pipeline Run Summary",
        "",
        f"- Run timestamp UTC: `{summary['run_timestamp_utc']}`",
        f"- Raw train rows: `{summary['raw_train_rows']}`",
        f"- Silver rows: `{summary['silver_rows']}`",
        f"- Forecast rows: `{summary['forecast_rows']}`",
        f"- Model: `{metrics['model']}`",
        f"- RMSE: `{metrics['rmse']}`",
        f"- MAE: `{metrics['mae']}`",
        f"- R2: `{metrics['r2']}`",
        f"- Top feature: `{metrics['top_feature']}`",
        f"- Quality checks passed: `{summary['quality_checks_passed']}`",
        f"- Quality checks failed: `{summary['quality_checks_failed']}`",
        "",
        "## Quality Checks",
        "",
        "| Check | Status | Severity | Detail |",
        "|---|---|---|---|",
    ]
    for check in checks:
        lines.append(f"| {check.name} | {check.status} | {check.severity} | {check.detail} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result, indent=2))

