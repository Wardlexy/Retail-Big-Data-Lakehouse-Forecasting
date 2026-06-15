# Retail Big Data Lakehouse Forecasting

Portfolio-grade big data project for Walmart-style retail sales forecasting. The project converts the original coursework report into a reproducible lakehouse pipeline with bronze, silver, and gold layers, forecasting features, model metrics, data quality checks, Spark-ready jobs, and dashboard-ready outputs.

## What This Project Shows

- Lakehouse architecture using raw, cleaned, and analytics-ready zones.
- Batch ingestion for retail sales, store metadata, and economic features.
- Data quality checks for schema, missing values, duplicate keys, and invalid sales.
- Feature engineering for holiday effects, lagged sales, rolling averages, and store-department baselines.
- Forecasting model for weekly sales.
- Gold-layer marts for business intelligence.
- Spark implementation reference for scalable processing.
- Local Python pipeline that can run without a Hadoop/Spark cluster.

## Business Question

> How can a retail leadership team forecast weekly sales and plan inventory around holiday demand, department behavior, and store performance?

## Architecture

```mermaid
flowchart LR
    A["Source CSV files: train, features, stores"] --> B["Bronze layer"]
    B --> C["Silver cleaning and joins"]
    C --> D["Feature engineering"]
    D --> E["Forecast model"]
    D --> F["Gold BI marts"]
    E --> G["Forecast metrics and predictions"]
    F --> H["Executive dashboard"]
    C --> I["Quality report"]
```

## Project Structure

```text
.
|-- pipeline/                 # Runnable local pipeline
|-- spark/                    # PySpark lakehouse job reference
|-- dags/                     # Airflow DAG example
|-- sql/                      # Analytics queries
|-- data/                     # Bronze, silver, and gold lakehouse outputs
|-- reports/                  # Quality, metrics, and portfolio summaries
|-- legacy/                   # Original coursework report
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pipeline.run_pipeline
```

If raw Walmart files do not exist, the pipeline generates a Walmart-style sample dataset:

- `data/source/train.csv`
- `data/source/features.csv`
- `data/source/stores.csv`

Main generated outputs:

- `data/bronze/`
- `data/silver/silver_sales.csv`
- `data/gold/gold_store_weekly_sales.csv`
- `data/gold/gold_department_performance.csv`
- `data/gold/gold_holiday_impact.csv`
- `reports/quality_report.json`
- `reports/model_metrics.json`
- `reports/pipeline_summary.md`

## Spark Run

The Spark job is included as a scalable reference implementation:

```powershell
spark-submit spark/spark_lakehouse_job.py
```

The local Python pipeline is the default because it runs on any laptop. The Spark job mirrors the same bronze-to-silver-to-gold design for larger data volumes.

## Portfolio Story

This project demonstrates how a retail business can move from raw weekly sales files to trusted forecasting outputs. It covers the work expected from a data engineer: ingestion, validation, transformation, feature engineering, modeling outputs, and analytics marts for business consumption.

## Legacy Coursework

The original group assignment report is preserved in `legacy/`.

