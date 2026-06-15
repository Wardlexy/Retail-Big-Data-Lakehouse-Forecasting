from __future__ import annotations

import numpy as np
import pandas as pd


def build_silver_sales(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    train = train.copy()
    features = features.copy()
    stores = stores.copy()

    train["Date"] = pd.to_datetime(train["Date"])
    features["Date"] = pd.to_datetime(features["Date"])

    train["Weekly_Sales"] = pd.to_numeric(train["Weekly_Sales"], errors="coerce")
    train = train.drop_duplicates(subset=["Store", "Dept", "Date"], keep="first")
    train = train.dropna(subset=["Weekly_Sales"])
    train = train[train["Weekly_Sales"] > 0].copy()

    silver = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
    silver = silver.merge(stores, on="Store", how="left")
    silver = silver.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)

    silver["Year"] = silver["Date"].dt.year
    silver["Month"] = silver["Date"].dt.month
    silver["WeekOfYear"] = silver["Date"].dt.isocalendar().week.astype(int)
    silver["StoreType_Code"] = silver["Type"].map({"A": 3, "B": 2, "C": 1}).fillna(0).astype(int)
    silver["Sales_Per_SqFt"] = (silver["Weekly_Sales"] / silver["Size"]).round(6)

    group = silver.groupby(["Store", "Dept"], group_keys=False)
    silver["Weekly_Sales_Lag1"] = group["Weekly_Sales"].shift(1)
    silver["Rolling_4W_Avg_Sales"] = group["Weekly_Sales"].shift(1).rolling(window=4, min_periods=1).mean()
    silver["Store_Dept_Historical_Avg_Sales"] = group["Weekly_Sales"].transform("mean")
    silver["Weekly_Sales_Lag1"] = silver["Weekly_Sales_Lag1"].fillna(silver["Store_Dept_Historical_Avg_Sales"])
    silver["Rolling_4W_Avg_Sales"] = silver["Rolling_4W_Avg_Sales"].fillna(silver["Store_Dept_Historical_Avg_Sales"])

    numeric_cols = [
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "Size",
        "Weekly_Sales_Lag1",
        "Rolling_4W_Avg_Sales",
        "Store_Dept_Historical_Avg_Sales",
    ]
    for col in numeric_cols:
        silver[col] = pd.to_numeric(silver[col], errors="coerce")
        silver[col] = silver[col].fillna(silver[col].median())

    silver["Date"] = silver["Date"].dt.strftime("%Y-%m-%d")
    return silver


def build_gold_marts(silver: pd.DataFrame, predictions: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    df = silver.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    store_weekly = (
        df.groupby(["Store", "Date", "Type", "Size", "IsHoliday"], as_index=False)
        .agg(
            weekly_sales=("Weekly_Sales", "sum"),
            avg_temperature=("Temperature", "mean"),
            avg_fuel_price=("Fuel_Price", "mean"),
            dept_count=("Dept", "nunique"),
        )
        .sort_values(["Store", "Date"])
    )

    department_performance = (
        df.groupby(["Dept"], as_index=False)
        .agg(
            total_sales=("Weekly_Sales", "sum"),
            avg_weekly_sales=("Weekly_Sales", "mean"),
            sales_per_sqft=("Sales_Per_SqFt", "mean"),
            holiday_sales=("Weekly_Sales", lambda s: s[df.loc[s.index, "IsHoliday"].astype(bool)].sum()),
        )
        .sort_values("total_sales", ascending=False)
    )

    holiday_impact = (
        df.groupby(["IsHoliday"], as_index=False)
        .agg(
            avg_weekly_sales=("Weekly_Sales", "mean"),
            total_sales=("Weekly_Sales", "sum"),
            records=("Weekly_Sales", "size"),
        )
        .sort_values("IsHoliday", ascending=False)
    )
    baseline = holiday_impact.loc[holiday_impact["IsHoliday"].astype(int) == 0, "avg_weekly_sales"]
    if not baseline.empty:
        holiday_impact["lift_vs_non_holiday_pct"] = (
            (holiday_impact["avg_weekly_sales"] / float(baseline.iloc[0]) - 1) * 100
        ).round(2)
    else:
        holiday_impact["lift_vs_non_holiday_pct"] = np.nan

    marts = {
        "gold_store_weekly_sales": store_weekly,
        "gold_department_performance": department_performance,
        "gold_holiday_impact": holiday_impact,
    }
    if predictions is not None:
        marts["gold_sales_forecast"] = predictions
    return marts

