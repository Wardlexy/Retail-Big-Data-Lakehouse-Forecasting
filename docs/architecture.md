# Architecture Notes

## Why A Lakehouse

Retail forecasting data naturally has multiple sources: sales transactions, store dimensions, and economic or calendar features. A lakehouse design keeps raw files available for traceability while producing curated datasets for analytics and machine learning.

## Layers

1. Bronze
   - Raw source files copied as-is.
   - Useful for replay, audit, and debugging.

2. Silver
   - Cleaned and joined sales data.
   - Removes duplicate store-department-week keys.
   - Filters invalid sales values.
   - Adds calendar, store type, sales density, lag, and rolling features.

3. Gold
   - Store weekly sales mart.
   - Department performance mart.
   - Holiday impact mart.
   - Forecast output mart.

## CEO-Level Outcome

The platform helps leadership decide where to place inventory, which departments need stronger holiday preparation, and which stores should be benchmarked or investigated. The goal is better planning, fewer stockouts, less overstock, and a clearer sales forecast.

