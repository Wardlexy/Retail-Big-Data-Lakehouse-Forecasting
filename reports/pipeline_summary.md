# Pipeline Run Summary

- Run timestamp UTC: `2026-06-15T03:57:39+00:00`
- Raw train rows: `9612`
- Silver rows: `9592`
- Forecast rows: `1919`
- Model: `numpy_linear_regression`
- RMSE: `766.06`
- MAE: `535.36`
- R2: `0.9699`
- Top feature: `Store_Dept_Historical_Avg_Sales`
- Quality checks passed: `7`
- Quality checks failed: `0`

## Quality Checks

| Check | Status | Severity | Detail |
|---|---|---|---|
| raw_train_rows_present | pass | error | rows=9612 |
| silver_rows_present | pass | error | rows=9592 |
| duplicate_sales_keys_removed | pass | error | duplicate keys=0 |
| weekly_sales_positive | pass | error | min weekly sales=1034.83 |
| no_missing_gold_sales | pass | error | missing=0 |
| holiday_values_binary | pass | error | values=[0, 1] |
| date_range_has_multiple_months | pass | warning | months=19 |
