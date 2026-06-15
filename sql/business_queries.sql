-- Top stores by total weekly sales
select
    Store,
    Type,
    round(sum(weekly_sales), 2) as total_sales,
    round(avg(weekly_sales), 2) as avg_weekly_sales
from gold_store_weekly_sales
group by Store, Type
order by total_sales desc
limit 10;

-- Holiday sales lift
select
    IsHoliday,
    round(avg(avg_weekly_sales), 2) as avg_dept_weekly_sales
from gold_holiday_impact
group by IsHoliday;

-- Departments that drive the most sales
select
    Dept,
    round(total_sales, 2) as total_sales,
    round(avg_weekly_sales, 2) as avg_weekly_sales,
    round(sales_per_sqft, 6) as sales_per_sqft
from gold_department_performance
order by total_sales desc;

-- Highest forecast errors for model review
select
    Store,
    Dept,
    Date,
    Weekly_Sales,
    Predicted_Weekly_Sales,
    Absolute_Error
from gold_sales_forecast
order by Absolute_Error desc
limit 25;

