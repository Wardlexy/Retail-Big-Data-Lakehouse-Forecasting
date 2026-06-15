from __future__ import annotations

import pandas as pd

from pipeline.generate_sample_data import generate_walmart_style_data
from pipeline.quality import has_blocking_failures, run_quality_checks
from pipeline.transform import build_gold_marts, build_silver_sales


def test_lakehouse_transformations(tmp_path):
    paths = generate_walmart_style_data(tmp_path / "source", seed=7)
    train = pd.read_csv(paths["train"])
    features = pd.read_csv(paths["features"])
    stores = pd.read_csv(paths["stores"])

    silver = build_silver_sales(train, features, stores)
    gold = build_gold_marts(silver)
    checks = run_quality_checks(train, silver, gold["gold_store_weekly_sales"])

    assert not has_blocking_failures(checks)
    assert silver[["Store", "Dept", "Date"]].duplicated().sum() == 0
    assert (silver["Weekly_Sales"] > 0).all()
    assert len(gold["gold_store_weekly_sales"]) > 0
    assert len(gold["gold_department_performance"]) > 0

