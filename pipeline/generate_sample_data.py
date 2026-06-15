from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_walmart_style_data(source_dir: Path, seed: int = 42) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    source_dir.mkdir(parents=True, exist_ok=True)

    stores = pd.DataFrame(
        {
            "Store": range(1, 16),
            "Type": rng.choice(["A", "B", "C"], size=15, p=[0.45, 0.35, 0.20]),
            "Size": rng.integers(35_000, 210_000, size=15),
        }
    )

    dates = pd.date_range("2023-01-06", periods=80, freq="W-FRI")
    features_records = []
    train_records = []

    for store_id, store_type, size in stores[["Store", "Type", "Size"]].itertuples(index=False):
        store_effect = size / 210_000
        type_effect = {"A": 1.20, "B": 1.00, "C": 0.82}[store_type]
        unemployment_base = rng.uniform(3.8, 8.5)
        cpi_base = rng.uniform(128, 230)

        for week_index, date in enumerate(dates):
            month = date.month
            is_holiday = int(month in [11, 12] or date.strftime("%m-%d") in {"02-10", "07-07"})
            seasonal = 1 + 0.16 * np.sin((month - 1) / 12 * 2 * np.pi)
            holiday_boost = 1.18 if is_holiday else 1.0
            temperature = 68 + 18 * np.sin((month - 3) / 12 * 2 * np.pi) + rng.normal(0, 5)
            fuel_price = 3.1 + 0.25 * np.sin(week_index / 12) + rng.normal(0, 0.08)
            cpi = cpi_base + week_index * 0.07 + rng.normal(0, 0.4)
            unemployment = unemployment_base + rng.normal(0, 0.18)

            features_records.append(
                {
                    "Store": store_id,
                    "Date": date.strftime("%Y-%m-%d"),
                    "Temperature": round(temperature, 2),
                    "Fuel_Price": round(fuel_price, 3),
                    "CPI": round(cpi, 3),
                    "Unemployment": round(unemployment, 3),
                    "IsHoliday": is_holiday,
                }
            )

            for dept in range(1, 9):
                dept_effect = 0.60 + dept * 0.11
                base_sales = 11_000 * type_effect * store_effect * dept_effect
                trend = 1 + week_index * 0.0016
                noise = rng.normal(0, base_sales * 0.08)
                weekly_sales = max(250, base_sales * seasonal * holiday_boost * trend + noise)
                train_records.append(
                    {
                        "Store": store_id,
                        "Dept": dept,
                        "Date": date.strftime("%Y-%m-%d"),
                        "Weekly_Sales": round(weekly_sales, 2),
                        "IsHoliday": is_holiday,
                    }
                )

    train = pd.DataFrame(train_records)
    features = pd.DataFrame(features_records)

    duplicate_rows = train.sample(12, random_state=seed)
    train = pd.concat([train, duplicate_rows], ignore_index=True)
    dirty_index = train.sample(8, random_state=seed + 1).index
    train.loc[dirty_index[:4], "Weekly_Sales"] = -100
    train.loc[dirty_index[4:], "Weekly_Sales"] = np.nan

    paths = {
        "train": source_dir / "train.csv",
        "features": source_dir / "features.csv",
        "stores": source_dir / "stores.csv",
    }
    train.to_csv(paths["train"], index=False)
    features.to_csv(paths["features"], index=False)
    stores.to_csv(paths["stores"], index=False)
    return paths

