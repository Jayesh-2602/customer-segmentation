"""
Phase 6: Power BI Data Model Export & Reporting Integration
Module: src/export_powerbi.py

Exports production-grade Star Schema datasets to CSV and Parquet for Power BI Desktop,
including dimensional tables, transaction fact tables, pre-computed cohort retention matrices,
and A/B testing experiment tables.
"""

import os
import duckdb
import pandas as pd


def export_powerbi_tables(
    db_path: str = "data/retail.duckdb",
    segments_parquet: str = "data/processed/customer_segments.parquet",
    predictions_parquet: str = "data/processed/customer_churn_predictions.parquet",
    ab_test_parquet: str = "data/processed/ab_test_simulation_results.parquet",
    export_dir: str = "data/processed/powerbi_export"
) -> None:
    """
    Consolidates data models into ready-to-import Power BI Star Schema tables.
    """
    os.makedirs(export_dir, exist_ok=True)
    con = duckdb.connect(database=db_path, read_only=True)
    
    print(f"[Phase 6] Exporting Power BI Star Schema datasets to {export_dir}...")
    
    # 1. Date Dimension
    df_date = con.execute("SELECT * FROM dim_date").df()
    df_date.to_csv(os.path.join(export_dir, "dim_date.csv"), index=False)
    df_date.to_parquet(os.path.join(export_dir, "dim_date.parquet"), index=False)
    print(f" -> dim_date: {len(df_date):,} rows")
    
    # 2. Product Dimension
    df_prod = con.execute("SELECT * FROM dim_products").df()
    df_prod.to_csv(os.path.join(export_dir, "dim_products.csv"), index=False)
    df_prod.to_parquet(os.path.join(export_dir, "dim_products.parquet"), index=False)
    print(f" -> dim_products: {len(df_prod):,} rows")
    
    # 3. Segments Metadata Dimension
    segments_meta = [
        {"segment_name": "Champions / VIP", "priority_tier": 1, "target_action": "VIP Loyalty Rewards & Early Drops", "persona_description": "High Frequency, Heavy Spend, Low Recency"},
        {"segment_name": "Potential Loyalists", "priority_tier": 2, "target_action": "Cross-Sell & Incentive Discounts", "persona_description": "Moderate Recency, Consistent Repeat Purchases"},
        {"segment_name": "At-Risk / Lapsed", "priority_tier": 3, "target_action": "Win-Back Email & 20% Reactivation Offer", "persona_description": "High Historical Spend, High Recency (>250 days)"},
        {"segment_name": "Hibernating / Lost", "priority_tier": 4, "target_action": "Low-Cost Automated Lifecycle Campaigns", "persona_description": "Highest Recency, Lowest Historical Spend"}
    ]
    df_seg_dim = pd.DataFrame(segments_meta)
    df_seg_dim.to_csv(os.path.join(export_dir, "dim_segments.csv"), index=False)
    df_seg_dim.to_parquet(os.path.join(export_dir, "dim_segments.parquet"), index=False)
    print(f" -> dim_segments: {len(df_seg_dim):,} rows")
    
    # 4. Customer Dimension (Enriched with ML Segments & Churn Predictions)
    df_cust_base = con.execute("SELECT * FROM dim_customers").df()
    
    if os.path.exists(segments_parquet):
        df_seg = pd.read_parquet(segments_parquet)[["customer_id", "segment_name", "cluster_id", "recency_days", "frequency_orders", "monetary_net_spend"]]
        df_cust_base = df_cust_base.merge(df_seg, on="customer_id", how="left")
    
    if os.path.exists(predictions_parquet):
        df_pred = pd.read_parquet(predictions_parquet)[["customer_id", "churn_probability", "predicted_churn", "churn_risk_tier"]]
        df_cust_base = df_cust_base.merge(df_pred, on="customer_id", how="left")
        
    df_cust_base["segment_name"] = df_cust_base["segment_name"].fillna("Potential Loyalists")
    df_cust_base["churn_risk_tier"] = df_cust_base["churn_risk_tier"].fillna("Moderate Risk")
    df_cust_base["churn_probability"] = df_cust_base["churn_probability"].fillna(0.5).round(4)
    
    df_cust_base.to_csv(os.path.join(export_dir, "dim_customers.csv"), index=False)
    df_cust_base.to_parquet(os.path.join(export_dir, "dim_customers.parquet"), index=False)
    print(f" -> dim_customers (Enriched): {len(df_cust_base):,} rows")
    
    # 5. Customer Transactions Fact Table (Verified Customer IDs)
    df_fact = con.execute("SELECT * FROM fact_transactions").df()
    df_fact.to_parquet(os.path.join(export_dir, "fact_transactions.parquet"), index=False)
    # Also export compressed or sample CSV for quick inspection
    df_fact.head(50000).to_csv(os.path.join(export_dir, "fact_transactions_sample50k.csv"), index=False)
    print(f" -> fact_transactions (Customer): {len(df_fact):,} rows (Parquet & 50k CSV sample)")
    
    # 6. Store-Wide Transactions Fact Table (All Sales & Guests)
    df_store = con.execute("SELECT * FROM fact_store_transactions").df()
    df_store.to_parquet(os.path.join(export_dir, "fact_store_transactions.parquet"), index=False)
    print(f" -> fact_store_transactions (Store-Wide): {len(df_store):,} rows (Parquet)")
    
    # 7. Cohort Retention Matrix (Pre-Aggregated)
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
    df_cohort.to_csv(os.path.join(export_dir, "fact_cohort_retention.csv"), index=False)
    df_cohort.to_parquet(os.path.join(export_dir, "fact_cohort_retention.parquet"), index=False)
    print(f" -> fact_cohort_retention: {len(df_cohort):,} rows")
    
    # 8. A/B Test Simulation Results Fact Table
    if os.path.exists(ab_test_parquet):
        df_ab = pd.read_parquet(ab_test_parquet)
        df_ab.to_csv(os.path.join(export_dir, "fact_ab_test_results.csv"), index=False)
        df_ab.to_parquet(os.path.join(export_dir, "fact_ab_test_results.parquet"), index=False)
        print(f" -> fact_ab_test_results: {len(df_ab):,} rows")
        
    con.close()
    print(f"[Phase 6] All Power BI datasets successfully exported to {export_dir}")


if __name__ == "__main__":
    export_powerbi_tables()
