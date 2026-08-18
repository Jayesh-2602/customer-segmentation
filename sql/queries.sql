-- ============================================================================
-- Customer Segmentation & Retention Analytics: Core Analytical SQL Queries
-- Database Engine: DuckDB / ANSI SQL compliant
-- ============================================================================

-- ----------------------------------------------------------------------------
-- QUERY 1: Monthly Cohort Retention Matrix (Customer-Attributed Data)
-- Purpose: Groups customers by their initial acquisition month (Cohort),
--          and tracks repeat purchasing behavior over subsequent months (M0, M1, ...).
-- Scope: fact_transactions (797,815 rows, 5,837 customers)
-- Techniques: Common Table Expressions (CTEs), Window Functions, Date Math.
-- ----------------------------------------------------------------------------
WITH customer_first_purchase AS (
    SELECT
        customer_id,
        MIN(invoice_date) AS cohort_first_date,
        STRFTIME(MIN(invoice_date), '%Y-%m') AS cohort_month
    FROM fact_transactions
    WHERE NOT is_cancellation
    GROUP BY customer_id
),
customer_monthly_activity AS (
    SELECT DISTINCT
        t.customer_id,
        c.cohort_month,
        (EXTRACT(YEAR FROM t.invoice_date) - EXTRACT(YEAR FROM c.cohort_first_date)) * 12 +
        (EXTRACT(MONTH FROM t.invoice_date) - EXTRACT(MONTH FROM c.cohort_first_date)) AS month_number
    FROM fact_transactions t
    JOIN customer_first_purchase c ON t.customer_id = c.customer_id
    WHERE NOT is_cancellation
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT customer_id) AS cohort_initial_size
    FROM customer_first_purchase
    GROUP BY cohort_month
),
cohort_retention_counts AS (
    SELECT
        a.cohort_month,
        s.cohort_initial_size,
        a.month_number,
        COUNT(DISTINCT a.customer_id) AS active_customers,
        ROUND(COUNT(DISTINCT a.customer_id) * 100.0 / s.cohort_initial_size, 2) AS retention_rate_pct
    FROM customer_monthly_activity a
    JOIN cohort_sizes s ON a.cohort_month = s.cohort_month
    GROUP BY a.cohort_month, s.cohort_initial_size, a.month_number
)
SELECT
    cohort_month,
    cohort_initial_size,
    month_number,
    active_customers,
    retention_rate_pct
FROM cohort_retention_counts
ORDER BY cohort_month ASC, month_number ASC;


-- ----------------------------------------------------------------------------
-- QUERY 2: Customer-Level RFM (Recency, Frequency, Monetary) Aggregation
-- Purpose: Computes base RFM features for unsupervised clustering and segmentation.
-- Scope: fact_transactions & dim_customers (Customer-attributed)
-- Reference Date: Fixed snapshot reference 1 day after dataset max date.
-- ----------------------------------------------------------------------------
WITH dataset_snapshot AS (
    SELECT MAX(invoice_date) + INTERVAL '1 day' AS snapshot_date
    FROM fact_transactions
),
customer_rfm_base AS (
    SELECT
        t.customer_id,
        c.primary_country AS country,
        DATEDIFF('day', MAX(t.invoice_date), s.snapshot_date) AS recency_days,
        COUNT(DISTINCT CASE WHEN NOT t.is_cancellation THEN t.invoice_no END) AS frequency_orders,
        ROUND(SUM(t.total_amount), 2) AS monetary_net_spend,
        COUNT(DISTINCT CASE WHEN t.is_cancellation THEN t.invoice_no END) AS cancellation_orders,
        SUM(CASE WHEN NOT t.is_cancellation THEN t.quantity ELSE 0 END) AS total_items_purchased,
        COUNT(DISTINCT t.stock_code) AS unique_products_purchased,
        DATEDIFF('day', MIN(t.invoice_date), MAX(t.invoice_date)) AS tenure_days
    FROM fact_transactions t
    CROSS JOIN dataset_snapshot s
    JOIN dim_customers c ON t.customer_id = c.customer_id
    GROUP BY t.customer_id, c.primary_country, s.snapshot_date
)
SELECT
    customer_id,
    country,
    recency_days,
    frequency_orders,
    monetary_net_spend,
    cancellation_orders,
    ROUND(cancellation_orders * 1.0 / NULLIF(frequency_orders + cancellation_orders, 0), 4) AS cancellation_rate,
    total_items_purchased,
    unique_products_purchased,
    tenure_days,
    ROUND(monetary_net_spend / NULLIF(frequency_orders, 0), 2) AS avg_order_value
FROM customer_rfm_base
WHERE frequency_orders > 0 AND monetary_net_spend > 0
ORDER BY monetary_net_spend DESC;


-- ----------------------------------------------------------------------------
-- QUERY 3: Store-Wide Monthly Revenue, Order Volume, AOV, and Return Rate Trends
-- Purpose: Comprehensive company-level monthly revenue performance including guest checkouts.
-- Scope: fact_store_transactions (1,027,016 rows, £19.01M total commercial volume)
-- ----------------------------------------------------------------------------
SELECT
    STRFTIME(invoice_date, '%Y-%m') AS year_month,
    COUNT(DISTINCT invoice_no) AS total_invoices,
    COUNT(DISTINCT CASE WHEN NOT is_cancellation THEN invoice_no END) AS valid_orders,
    COUNT(DISTINCT CASE WHEN is_cancellation THEN invoice_no END) AS cancellation_orders,
    COUNT(DISTINCT customer_id) AS active_customer_keys,
    ROUND(SUM(CASE WHEN NOT is_cancellation THEN total_amount ELSE 0 END), 2) AS gross_revenue,
    ROUND(SUM(CASE WHEN is_cancellation THEN ABS(total_amount) ELSE 0 END), 2) AS return_amount,
    ROUND(SUM(total_amount), 2) AS net_revenue,
    ROUND(SUM(total_amount) / NULLIF(COUNT(DISTINCT CASE WHEN NOT is_cancellation THEN invoice_no END), 0), 2) AS avg_order_value,
    ROUND(COUNT(DISTINCT CASE WHEN is_cancellation THEN invoice_no END) * 100.0 / NULLIF(COUNT(DISTINCT invoice_no), 0), 2) AS cancellation_invoice_pct
FROM fact_store_transactions
GROUP BY STRFTIME(invoice_date, '%Y-%m')
ORDER BY year_month ASC;


-- ----------------------------------------------------------------------------
-- QUERY 4: Store-Wide Geographic Market Penetration & Revenue Share
-- Purpose: Analyzes entire enterprise sales across all geographic territories.
-- Scope: fact_store_transactions (1,027,016 rows)
-- ----------------------------------------------------------------------------
SELECT
    country,
    COUNT(DISTINCT invoice_no) AS total_orders,
    ROUND(SUM(total_amount), 2) AS total_net_revenue,
    ROUND(SUM(total_amount) * 100.0 / SUM(SUM(total_amount)) OVER(), 2) AS revenue_share_pct,
    COUNT(DISTINCT CASE WHEN customer_id != 'GUEST' THEN customer_id END) AS identified_customers,
    ROUND(SUM(CASE WHEN customer_id = 'GUEST' THEN total_amount ELSE 0 END) * 100.0 / NULLIF(SUM(total_amount), 0), 2) AS guest_revenue_share_pct
FROM fact_store_transactions
GROUP BY country
ORDER BY total_net_revenue DESC;
