# Data Cleaning & Sequential Transformation Funnel

**Dataset:** UCI Online Retail II  
**Generated:** 2026-08-18 12:12:08  
**Output Targets:**
1. **Store-Level Commercial Transactions:** `data/processed/cleaned_retail_all.parquet` (1,027,016 rows)
2. **Customer-Attributed Transactions:** `data/processed/cleaned_retail.parquet` (797,815 rows)

---

## 1. Sequential Cleaning Funnel (No Double-Counting)

Each step below is applied sequentially to the output of the preceding step, ensuring mutually exclusive, non-overlapping row counts.

| Funnel Step | Input Rows | Output Rows | Excluded Rows | Step Attrition (%) | Cumulative Retained (%) | Target Scope | Business Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Deduplication | 1,067,371 | 1,033,036 | 34,335 | 3.22% | 96.78% | **All Transactions** | Eliminates identical transaction lines caused by batch upload retries. |
| 2. Valid Price Filter (Price > 0) | 1,033,036 | 1,027,017 | 6,019 | 0.58% | 96.22% | **All Transactions** | Excludes administrative adjustments, giveaways, postage reversals, and bad debt writes. |
| 3. Quantity/Cancellation Consistency | 1,027,017 | 1,027,016 | 1 | 0.00% | 96.22% | **All Transactions** | Preserves valid positive sales and negative returns (C-invoices); filters 0-quantity rows. |
| 4. Customer ID Filter (Customer Analytics) | 1,027,016 | 797,815 | 229,201 | 22.32% | 74.75% | **Customer Pipeline Only** | Required for customer RFM clustering, churn modeling, cohort retention, and A/B testing. |

---

## 2. Scope & Dataset Partitioning Architecture

| Dataset Layer | Row Count | Net Revenue (£) | Unique Customers | Analytical Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Store-Level Commercial Dataset** (`cleaned_retail_all.parquet`) | **1,027,016** | **£17,998,397.02** | N/A (includes guests) | Overall company revenue trends, country market share, macro monthly order volumes |
| **Customer-Attributed Dataset** (`cleaned_retail.parquet`) | **797,815** | **£14,874,629.74** | **5,837** | Customer RFM segmentation, KMeans clustering, cohort retention matrix, churn prediction, A/B retention testing |

---

## 3. Treatment of Cancellations & Returns (19,104 Invoices)

* **Behavior:** Invoices starting with `C` or with negative quantities represent product returns and order cancellations.
* **Treatment:** These rows are **NOT** dropped. They are preserved with `is_cancellation = True` and signed `total_amount = Quantity * Price` (negative value).
* **Rationale:**
  1. *Financial Accuracy:* Correctly offsets gross spend, ensuring true net revenue (£17.99M store-level, £14.87M customer-level).
  2. *Predictive Churn Signal:* Return frequency and cancellation rate provide critical feature signals for customer dissatisfaction in CatBoost churn modeling.
