from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_dataset(df: pd.DataFrame, path_without_extension: Path) -> Path:
    path_without_extension.parent.mkdir(parents=True, exist_ok=True)
    try:
        parquet_path = path_without_extension.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        csv_path = path_without_extension.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

