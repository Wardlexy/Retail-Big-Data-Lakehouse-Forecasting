from __future__ import annotations

from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, month, sum as spark_sum, to_date, weekofyear, year


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    spark = (
        SparkSession.builder.appName("retail-big-data-lakehouse-forecasting")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    source = PROJECT_ROOT / "data" / "source"
    bronze = PROJECT_ROOT / "data" / "bronze_spark"
    silver = PROJECT_ROOT / "data" / "silver_spark"
    gold = PROJECT_ROOT / "data" / "gold_spark"

    train = spark.read.option("header", True).option("inferSchema", True).csv(str(source / "train.csv"))
    features = spark.read.option("header", True).option("inferSchema", True).csv(str(source / "features.csv"))
    stores = spark.read.option("header", True).option("inferSchema", True).csv(str(source / "stores.csv"))

    train.write.mode("overwrite").parquet(str(bronze / "train"))
    features.write.mode("overwrite").parquet(str(bronze / "features"))
    stores.write.mode("overwrite").parquet(str(bronze / "stores"))

    silver_sales = (
        train.dropDuplicates(["Store", "Dept", "Date"])
        .filter(col("Weekly_Sales").isNotNull() & (col("Weekly_Sales") > 0))
        .withColumn("Date", to_date(col("Date")))
        .join(features.withColumn("Date", to_date(col("Date"))), ["Store", "Date", "IsHoliday"], "left")
        .join(stores, "Store", "left")
        .withColumn("Year", year(col("Date")))
        .withColumn("Month", month(col("Date")))
        .withColumn("WeekOfYear", weekofyear(col("Date")))
    )
    silver_sales.write.mode("overwrite").parquet(str(silver / "sales"))

    gold_store_weekly = (
        silver_sales.groupBy("Store", "Date", "Type", "Size", "IsHoliday")
        .agg(
            spark_sum("Weekly_Sales").alias("weekly_sales"),
            avg("Temperature").alias("avg_temperature"),
            avg("Fuel_Price").alias("avg_fuel_price"),
        )
        .orderBy("Store", "Date")
    )
    gold_store_weekly.write.mode("overwrite").parquet(str(gold / "store_weekly_sales"))

    indexer = StringIndexer(inputCol="Type", outputCol="StoreType_Code", handleInvalid="keep")
    feature_columns = ["Store", "Dept", "IsHoliday", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Size", "Month", "WeekOfYear", "StoreType_Code"]
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features", handleInvalid="keep")
    model = RandomForestRegressor(featuresCol="features", labelCol="Weekly_Sales", seed=42, numTrees=80)
    pipeline = Pipeline(stages=[indexer, assembler, model])

    train_df, test_df = silver_sales.randomSplit([0.8, 0.2], seed=42)
    fitted = pipeline.fit(train_df)
    predictions = fitted.transform(test_df)

    evaluator = RegressionEvaluator(labelCol="Weekly_Sales", predictionCol="prediction", metricName="rmse")
    rmse = evaluator.evaluate(predictions)
    print(f"Spark RMSE: {rmse:.2f}")

    predictions.select("Store", "Dept", "Date", "Weekly_Sales", "prediction").write.mode("overwrite").parquet(
        str(gold / "sales_forecast")
    )
    spark.stop()


if __name__ == "__main__":
    main()

