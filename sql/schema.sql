-- SQL Schema Definition for Customer Analytics (DuckDB)
-- Dimensional Star Schema

-- 1. Date Dimension
CREATE OR REPLACE TABLE dim_date AS
WITH date_spine AS (
    SELECT UNNEST(GENERATE_SERIES(DATE '2009-12-01', DATE '2011-12-31', INTERVAL '1 day'))::DATE AS full_date
)
SELECT
    STRFTIME(full_date, '%Y%m%d')::INTEGER AS date_key,
    full_date,
    EXTRACT(YEAR FROM full_date)::INTEGER AS year,
    EXTRACT(QUARTER FROM full_date)::INTEGER AS quarter,
    EXTRACT(MONTH FROM full_date)::INTEGER AS month,
    STRFTIME(full_date, '%B') AS month_name,
    STRFTIME(full_date, '%Y-%m') AS year_month,
    EXTRACT(DOW FROM full_date)::INTEGER AS day_of_week,
    STRFTIME(full_date, '%A') AS day_name,
    CASE WHEN EXTRACT(DOW FROM full_date) IN (0, 6) THEN TRUE ELSE FALSE END AS is_weekend
FROM date_spine;

-- 2. Product Dimension
CREATE OR REPLACE TABLE dim_products AS
SELECT
    StockCode AS stock_code,
    -- Select the most frequently occurring description for each stock code
    MODE(Description) AS description,
    MEDIAN(Price) AS typical_unit_price,
    SUM(CASE WHEN NOT is_cancellation THEN Quantity ELSE 0 END) AS total_units_sold,
    COUNT(DISTINCT Invoice) AS total_invoices_included
FROM raw_cleaned_retail
GROUP BY StockCode;

-- 3. Customer Dimension
CREATE OR REPLACE TABLE dim_customers AS
SELECT
    "Customer ID" AS customer_id,
    MODE(Country) AS primary_country,
    MIN(InvoiceDate) AS first_invoice_date,
    MAX(InvoiceDate) AS last_invoice_date,
    COUNT(DISTINCT CASE WHEN NOT is_cancellation THEN Invoice END) AS total_valid_orders,
    COUNT(DISTINCT CASE WHEN is_cancellation THEN Invoice END) AS total_cancellations,
    ROUND(SUM(total_amount), 2) AS lifetime_net_revenue
FROM raw_cleaned_retail
GROUP BY "Customer ID";

-- 4. Transaction Fact Table
CREATE OR REPLACE TABLE fact_transactions AS
SELECT
    Invoice AS invoice_no,
    "Customer ID" AS customer_id,
    StockCode AS stock_code,
    InvoiceDate AS invoice_timestamp,
    CAST(InvoiceDate AS DATE) AS invoice_date,
    STRFTIME(InvoiceDate, '%Y%m%d')::INTEGER AS date_key,
    Quantity AS quantity,
    Price AS unit_price,
    ROUND(total_amount, 2) AS total_amount,
    is_cancellation
FROM raw_cleaned_retail;
