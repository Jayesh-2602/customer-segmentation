# Data Cleaning & Transformation Audit Log

**Dataset:** UCI Online Retail II  
**Generated:** 2026-08-18 11:32:58  
**Output Target:** `data/processed/cleaned_retail.parquet`

---

## 1. Executive Summary & Row Attrition Waterfall

* **Raw Input Records:** 1,067,371 rows
* **Final Cleaned Records:** 797,815 rows (74.75% retained)
* **Analyzable Unique Customers:** 5,939
* **Regular Purchase Records:** 779,425 (97.69%)
* **Cancellation / Return Records:** 18,390 (2.31%)
* **Total Net Processed Revenue:** £16,289,991.29

---

## 2. Transformation Step Audit Trail

| Step | Rows Before | Rows After | Rows Excluded | Step Attrition (%) | Cumulative Attrition (%) | Business Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Deduplication | 1,067,371 | 1,033,036 | 34,335 | 3.22% | 3.22% | Eliminate identical transaction lines resulting from batch upload or transmission retries. |
| 2. Customer ID Filter | 1,033,036 | 797,885 | 235,151 | 22.76% | 25.25% | Customer analytics (RFM segmentation, churn prediction, cohort retention) strictly requires a verified customer key. |
| 3. Valid Price Filter (Price > 0) | 797,885 | 797,815 | 70 | 0.01% | 25.25% | Remove administrative corrections, giveaways, postage fee reversals, and bad debt adjustments with non-positive prices. |
| 4. Quantity/Cancellation Consistency | 797,815 | 797,815 | 0 | 0.00% | 25.25% | Enforce business invariant: positive quantity for regular sales; negative quantity for cancellation/return records. |

---

## 3. Treatment of Business-Critical Edge Cases

### A. Missing Customer IDs (Guest Checkout / Aggregated Invoices)
* **Impact:** 235,934 duplicate-pruned rows (22.84%) lacked a customer identifier.
* **Decision:** Excluded from customer-level behavioral pipelines (RFM segmentation, churn prediction, cohort retention).
* **Justification:** Without a customer key, individual transaction histories, recency, and retention dynamics cannot be mathematically attributed.

### B. Cancellations & Returns (Invoices Starting with 'C')
* **Impact:** 18,390 rows (2.31% of cleaned data).
* **Decision:** Preserved in the transaction dataset with `is_cancellation = True` and signed `total_amount = Quantity * Price` (negative value).
* **Justification:**
  1. *Financial Integrity:* Ensures customer monetary value ($M$) reflects true net revenue, preventing revenue overstatement.
  2. *Behavioral Signal:* Return frequency is a high-value predictor for customer dissatisfaction and churn modeling.

### C. Zero and Negative Unit Prices
* **Impact:** Rows with `Price <= 0` (sample codes: `AMAZON FEE`, `Adjust bad debt`, `Manual`).
* **Decision:** Excluded from analytical transactions.
* **Justification:** These represent non-commercial accounting adjustments, inventory write-offs, or system errors rather than legitimate customer purchases.

---

## 4. Final Output Schema

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `Invoice` | `string` | Unique invoice transaction code |
| `StockCode` | `string` | Product SKU identifier |
| `Description` | `string` | Standardized product title |
| `Quantity` | `int64` | Units purchased (positive) or returned (negative) |
| `InvoiceDate` | `timestamp[ns]` | Timestamp of transaction |
| `Price` | `float64` | Unit price in GBP (£) |
| `Customer ID` | `string` | Unique customer entity identifier |
| `Country` | `string` | Billing/shipping destination country |
| `is_cancellation` | `boolean` | Flag for return/cancellation event |
| `total_amount` | `float64` | Net financial line value in GBP (£) |
