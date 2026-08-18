"""
Phase 2: DuckDB SQL Pipeline & Relational Modeling
Module: src/sql_pipeline.py

Builds a high-performance dimensional star schema in DuckDB,
supporting both:
1. Store-Wide Commercial Analytics (fact_store_transactions: 1,027,016 rows)
2. Customer-Attributed Analytics (fact_transactions: 797,815 rows)
"""

import os
import duckdb
import pandas as pd


def build_duckdb_warehouse(
    customer_parquet_path: str = "data/processed/cleaned_retail.parquet",
    store_parquet_path: str = "data/processed/cleaned_retail_all.parquet",
    db_path: str = "data/retail.duckdb",
    schema_sql_path: str = "sql/schema.sql"
) -> duckdb.DuckDBPyConnection:
    """
    Initializes DuckDB warehouse, registers parquet data, and builds star schema tables.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = duckdb.connect(database=db_path)
    
    print(f"[Phase 2] Loading customer parquet ({customer_parquet_path}) and store parquet ({store_parquet_path})...")
    con.execute(f"CREATE OR REPLACE VIEW raw_cleaned_retail AS SELECT * FROM read_parquet('{customer_parquet_path}')")
    con.execute(f"CREATE OR REPLACE VIEW raw_cleaned_retail_all AS SELECT * FROM read_parquet('{store_parquet_path}')")
    
    print(f"[Phase 2] Executing dimensional schema DDL from {schema_sql_path}...")
    with open(schema_sql_path, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    
    con.execute(schema_sql)
    
    # Verify table row counts
    dim_cust_count = con.execute("SELECT COUNT(*) FROM dim_customers").fetchone()[0]
    dim_prod_count = con.execute("SELECT COUNT(*) FROM dim_products").fetchone()[0]
    dim_date_count = con.execute("SELECT COUNT(*) FROM dim_date").fetchone()[0]
    fact_cust_count = con.execute("SELECT COUNT(*) FROM fact_transactions").fetchone()[0]
    fact_store_count = con.execute("SELECT COUNT(*) FROM fact_store_transactions").fetchone()[0]
    
    print(f" -> dim_customers: {dim_cust_count:,} rows")
    print(f" -> dim_products: {dim_prod_count:,} rows")
    print(f" -> dim_date: {dim_date_count:,} rows")
    print(f" -> fact_transactions (Customer): {fact_cust_count:,} rows")
    print(f" -> fact_store_transactions (Store-Wide): {fact_store_count:,} rows")
    
    return con


def run_analytical_queries(db_path: str = "data/retail.duckdb") -> dict:
    """
    Executes core analytical SQL queries against the DuckDB dimensional model.
    """
    con = duckdb.connect(database=db_path, read_only=True)
    
    # Query 1: Cohort Retention Matrix (Customer Level)
    cohort_query = """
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
        SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_initial_size
        FROM customer_first_purchase
        GROUP BY cohort_month
    )
    SELECT
        a.cohort_month,
        s.cohort_initial_size,
        a.month_number,
        COUNT(DISTINCT a.customer_id) AS active_customers,
        ROUND(COUNT(DISTINCT a.customer_id) * 100.0 / s.cohort_initial_size, 2) AS retention_rate_pct
    FROM customer_monthly_activity a
    JOIN cohort_sizes s ON a.cohort_month = s.cohort_month
    GROUP BY a.cohort_month, s.cohort_initial_size, a.month_number
    ORDER BY a.cohort_month ASC, a.month_number ASC;
    """
    df_cohort = con.execute(cohort_query).df()
    print(f"[Phase 2] Cohort retention query executed ({len(df_cohort):,} cohort-month cells).")
    
    # Query 2: RFM Aggregation (Customer Level)
    rfm_query = """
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
    """
    df_rfm = con.execute(rfm_query).df()
    print(f"[Phase 2] RFM aggregation query executed ({len(df_rfm):,} customer profiles).")
    
    # Query 3: Store-Wide Monthly Trends
    trends_query = """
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
    """
    df_trends = con.execute(trends_query).df()
    print(f"[Phase 2] Store-wide monthly trends query executed ({len(df_trends)} monthly periods).")
    
    # Query 4: Store-Wide Country Breakdown
    country_query = """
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
    """
    df_country = con.execute(country_query).df()
    print(f"[Phase 2] Store-wide country breakdown query executed ({len(df_country)} countries).")
    
    con.close()
    
    return {
        "cohort": df_cohort,
        "rfm": df_rfm,
        "trends": df_trends,
        "country": df_country
    }


if __name__ == "__main__":
    build_duckdb_warehouse()
    run_analytical_queries()
