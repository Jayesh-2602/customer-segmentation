# Raw Dataset Profile: UCI Online Retail II

**Generated:** 2026-08-18 11:32:55  
**Dataset Source:** UCI Machine Learning Repository / Kaggle (`mashlyn/online-retail-ii-uci`)  
**Scope:** Real-world e-commerce transaction logs from a UK-based online retail enterprise spanning December 2009 to December 2011.

---

## 1. High-Level Summary Dimensions

| Metric | Value |
| :--- | :--- |
| **Total Raw Records** | 1,067,371 |
| **Total Columns** | 8 |
| **Date Range** | 2009-12-01 07:45 to 2011-12-09 12:50 (738 days / ~24 months) |
| **Unique Invoices** | 53,628 |
| **Unique Customer IDs** | 5,942 |
| **Unique Products (StockCodes)** | 5,305 |
| **Unique Geographic Markets** | 43 |
| **Exact Duplicate Rows** | 34,335 (3.22%) |

---

## 2. Missing Value Analysis

| Column Name | Data Type | Missing Count | Missing Percentage | Action Plan |
| :--- | :--- | :--- | :--- | :--- |
| `Invoice` | `object` | 0 | 0.00% | Valid primary key component |
| `StockCode` | `object` | 0 | 0.00% | Product SKU identifier |
| `Description` | `object` | 4,382 | 0.41% | Clean text or fill from StockCode mapping |
| `Quantity` | `int64` | 0 | 0.00% | Numerical quantity |
| `InvoiceDate` | `object` | 0 | 0.00% | Timestamp format conversion |
| `Price` | `float64` | 0 | 0.00% | Unit price in GBP (£) |
| `Customer ID` | `float64` | 243,007 | 22.77% | **Critical:** Must be excluded for customer-level segmentation & churn |
| `Country` | `object` | 0 | 0.00% | Geographic market categorical |

---

## 3. Transaction Anomalies & Business Characteristics

| Anomaly Type | Count | Percentage of Total | Business & Data Interpretation |
| :--- | :--- | :--- | :--- |
| **Cancelled Orders (`Invoice` starts with 'C')** | 19,494 | 1.83% | Return transactions with negative quantities. Kept as return signal & net revenue offset. |
| **Negative Quantities (`Quantity` < 0)** | 22,950 | 2.15% | Associated with cancellations, returns, and inventory adjustments. |
| **Zero Unit Price (`Price` == 0)** | 6,202 | 0.58% | Promotional giveaways, system adjustments, or administrative writes. Excluded. |
| **Negative Unit Price (`Price` < 0)** | 5 | 0.0005% | Accounting correction entries (e.g., 'Adjust bad debt'). Excluded. |

---

## 4. Geographic Distribution (Top 5 Markets)

| Country | Transaction Count | Volume Share |
| :--- | :--- | :--- |
| United Kingdom | 981,330 | 91.94% |
| EIRE | 17,866 | 1.67% |
| Germany | 17,624 | 1.65% |
| France | 14,330 | 1.34% |
| Netherlands | 5,140 | 0.48% |

---

## 5. Architectural Implications for Downstream Pipeline

1. **Customer Segmentation & Churn Modeling:** Requires unambiguous customer tracking. The 243,007 rows missing `Customer ID` (22.77%) must be pruned from customer-level modeling datasets, while noting their aggregate share.
2. **Net Revenue Accuracy:** Cancellations must subtract from monetary total (`Quantity * Price`), reflecting accurate customer lifetime value (LTV).
3. **Behavioral Feature Engineering:** Cancellation rate and return frequency provide strong predictive signals for customer dissatisfaction and churn.
