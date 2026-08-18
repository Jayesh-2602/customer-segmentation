# Raw Dataset Profile: UCI Online Retail II

**Generated:** 2026-08-18 12:12:01  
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

## 2. Missing Value Analysis (Raw Data)

| Column Name | Data Type | Missing Count | Missing Percentage | Action Plan |
| :--- | :--- | :--- | :--- | :--- |
| `Invoice` | `object` | 0 | 0.00% | Primary transaction key |
| `StockCode` | `object` | 0 | 0.00% | Product SKU identifier |
| `Description` | `object` | 4,382 | 0.41% | Clean text or map from StockCode |
| `Quantity` | `int64` | 0 | 0.00% | Units purchased/returned |
| `InvoiceDate` | `object` | 0 | 0.00% | Standardized timestamp |
| `Price` | `float64` | 0 | 0.00% | Unit price in GBP (£) |
| `Customer ID` | `float64` | 243,007 | 22.77% | Retained for store-wide revenue; filtered for customer segmentation/churn |
| `Country` | `object` | 0 | 0.00% | Geographic market categorical |

---

## 3. Geographic Distribution (Top 5 Markets)

| Country | Transaction Count | Volume Share |
| :--- | :--- | :--- |
| United Kingdom | 981,330 | 91.94% |
| EIRE | 17,866 | 1.67% |
| Germany | 17,624 | 1.65% |
| France | 14,330 | 1.34% |
| Netherlands | 5,140 | 0.48% |
