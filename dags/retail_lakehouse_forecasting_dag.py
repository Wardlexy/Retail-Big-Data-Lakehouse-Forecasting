from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="retail_big_data_lakehouse_forecasting",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    tags=["portfolio", "big-data", "lakehouse", "forecasting"],
) as dag:
    run_pipeline = BashOperator(
        task_id="run_retail_lakehouse_forecasting",
        bash_command="cd /opt/airflow/project && python -m pipeline.run_pipeline",
    )

