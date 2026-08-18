# Power BI Data Modeling & Report Construction Guide

**Dataset Location:** `data/processed/powerbi_export/`  
**Data Model Architecture:** Classical Star Schema with Snowflaked Segment Metadata

---

## 1. Dimensional Model Relationships

```mermaid
erDiagram
    dim_customers ||--o{ fact_transactions : "customer_id (1:Many)"
    dim_products ||--o{ fact_transactions : "stock_code (1:Many)"
    dim_date ||--o{ fact_transactions : "date_key (1:Many)"
    dim_segments ||--o{ dim_customers : "segment_name (1:Many)"
    dim_customers ||--o{ fact_ab_test_results : "customer_id (1:1)"
```

### Table Relationships Configuration

| From Table (Dimension) | Primary Key | To Table (Fact) | Foreign Key | Cardinality | Cross Filter Direction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dim_customers` | `customer_id` | `fact_transactions` | `customer_id` | 1 to Many (`1:*`) | Single |
| `dim_products` | `stock_code` | `fact_transactions` | `stock_code` | 1 to Many (`1:*`) | Single |
| `dim_date` | `date_key` | `fact_transactions` | `date_key` | 1 to Many (`1:*`) | Single |
| `dim_segments` | `segment_name` | `dim_customers` | `segment_name` | 1 to Many (`1:*`) | Both |
| `dim_customers` | `customer_id` | `fact_ab_test_results` | `customer_id` | 1 to 1 (`1:1`) | Both |

---

## 2. Recommended Power BI Report Page Layouts

### Page 1: Executive Revenue & Customer Performance
* **Top KPIs:** Total Net Revenue (£16.29M), Valid Orders (37k), Active Customers (5.8k), Overall AOV (£436).
* **Visual 1 (Line Chart):** Monthly Gross Revenue vs Net Revenue vs Returns over Time (`dim_date[year_month]`).
* **Visual 2 (Bar Chart):** Top 10 International Markets by Net Revenue (`dim_customers[primary_country]`).
* **Visual 3 (Donut Chart):** Return Amount vs Net Revenue share.

### Page 2: Customer RFM Segmentation & Personas
* **Visual 1 (Treemap / Donut):** Customer Share % and Revenue Share % by `dim_segments[segment_name]`.
* **Visual 2 (Scatter Plot):** Recency (Days) vs Monetary Net Spend (Log £), colored by Segment with Bubble Size = Frequency.
* **Visual 3 (Table / Matrix):** Segment Personas Deep-Dive: Average Recency, Average Order Frequency, Average Spend, and Targeted Action.

### Page 3: Monthly Cohort Retention Matrix
* **Visual 1 (Matrix Table):**
  * Rows: `fact_cohort_retention[cohort_month]` (Acquisition Cohort)
  * Columns: `fact_cohort_retention[month_number]` ($M_0, M_1, M_2, \dots, M_{12}$)
  * Values: `[Cohort Retention %]` with Conditional Formatting Gradient (Dark Green at 100% to White at 0%).
* **Visual 2 (Line Chart):** Average Retention Decay Curve across cohorts over Month 1 to Month 12.

### Page 4: ML Churn Risk & Retention Campaign A/B Test
* **Visual 1 (Gauge / Card):** High-Risk Customer Count and At-Risk Revenue Pipeline (£).
* **Visual 2 (Histogram / Distribution):** Predicted Churn Probability Distribution across Customer Base.
* **Visual 3 (Clustered Bar Chart):** A/B Test Churn Rate Comparison (Control: 78.2% vs Treatment: 73.1% with Error Bars).
* **Visual 4 (Card KPI / Lift Callout):** Incremental Revenue Lift (+£39.43 / +45.8% spend increase per customer in Treatment).
"""
    with open("powerbi/data_model_guide.md", "w", encoding="utf-8") as f:
        f.write(report_content)
    print("[Phase 6] Data model guide saved to powerbi/data_model_guide.md")
