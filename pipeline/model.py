from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "Store",
    "Dept",
    "IsHoliday",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Size",
    "Month",
    "WeekOfYear",
    "StoreType_Code",
    "Weekly_Sales_Lag1",
    "Rolling_4W_Avg_Sales",
    "Store_Dept_Historical_Avg_Sales",
]


def train_forecast_model(silver: pd.DataFrame, reports_dir: Path) -> tuple[pd.DataFrame, dict[str, float | str]]:
    df = silver.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    split_date = df["Date"].quantile(0.80)
    train_df = df[df["Date"] <= split_date].copy()
    test_df = df[df["Date"] > split_date].copy()
    if test_df.empty:
        test_df = df.tail(max(1, len(df) // 5)).copy()
        train_df = df.drop(test_df.index).copy()

    X_train = train_df[FEATURE_COLUMNS].astype(float)
    y_train = train_df["Weekly_Sales"].astype(float)
    X_test = test_df[FEATURE_COLUMNS].astype(float)
    y_test = test_df["Weekly_Sales"].astype(float)

    model_name = "numpy_linear_regression"
    feature_importance = pd.DataFrame()
    try:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=3, n_jobs=-1)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        model_name = "random_forest_regressor"
        feature_importance = pd.DataFrame(
            {"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
    except Exception:
        means = X_train.mean()
        stds = X_train.std().replace(0, 1)
        X_train_scaled = (X_train - means) / stds
        X_test_scaled = (X_test - means) / stds
        X_train_np = np.c_[np.ones(len(X_train_scaled)), X_train_scaled.to_numpy()]
        X_test_np = np.c_[np.ones(len(X_test_scaled)), X_test_scaled.to_numpy()]
        coefficients = np.linalg.pinv(X_train_np.T @ X_train_np) @ X_train_np.T @ y_train.to_numpy()
        predictions = X_test_np @ coefficients
        feature_importance = pd.DataFrame(
            {"feature": FEATURE_COLUMNS, "importance": np.abs(coefficients[1:])}
        ).sort_values("importance", ascending=False)

    forecast = test_df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
    forecast["Predicted_Weekly_Sales"] = predictions.round(2)
    forecast["Absolute_Error"] = (forecast["Weekly_Sales"] - forecast["Predicted_Weekly_Sales"]).abs().round(2)

    rmse = float(np.sqrt(np.mean((y_test.to_numpy() - predictions) ** 2)))
    mae = float(np.mean(np.abs(y_test.to_numpy() - predictions)))
    ss_res = float(np.sum((y_test.to_numpy() - predictions) ** 2))
    ss_tot = float(np.sum((y_test.to_numpy() - y_test.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0

    reports_dir.mkdir(parents=True, exist_ok=True)
    feature_importance.to_csv(reports_dir / "feature_importance.csv", index=False)

    metrics: dict[str, float | str] = {
        "model": model_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2": round(float(r2), 4),
        "top_feature": str(feature_importance.iloc[0]["feature"]),
    }
    (reports_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return forecast, metrics
