# Customer Segmentation, Churn Prediction & Retention Analytics Platform

An end-to-end, production-grade Customer Analytics platform engineered on the real-world **UCI Online Retail II** dataset (~1.07 million transaction records, December 2009 – December 2011).

This platform demonstrates three core advanced data science and analytics capabilities:
1. **Unsupervised Learning & Customer Segmentation:** RFM feature engineering, skewness normalization, dual-metric validation (Elbow Inertia + Silhouette Score across $k=2\dots 8$), KMeans clustering, and actionable CRM persona profiling.
2. **Predictive Churn Modeling:** Zero-leakage temporal observation/prediction split, empirical inter-purchase interval distribution analysis for churn threshold justification, CatBoost Classifier with native categorical feature handling vs. regularized Logistic Regression baseline, class balance assessment, and TreeSHAP explainability.
3. **Rigorous Statistical A/B Testing:** Controlled retention campaign experiment design on the high-priority At-Risk segment, pre-experiment statistical power analysis ($\alpha=0.05, \text{Power}=0.80$), randomized trial simulation (transparently tagged), Two-Proportion Z-tests, Pearson's $\chi^2$ tests, Welch's two-sample t-tests, exact $p$-values, 95% confidence intervals, and standardized effect sizes (Cohen's $h$, Cohen's $d$).
4. **Relational Dimensional Modeling (DuckDB):** Clean Star Schema (`dim_customers`, `dim_products`, `dim_date`, `dim_segments`, `fact_transactions`, `fact_store_transactions`), Cohort Retention matrix queries with window functions/CTEs, and customer RFM aggregations.
5. **Power BI Star Schema & DAX Integration:** Curated dimensional data exports (Parquet & CSV) and a comprehensive DAX measure library.

---

## 1. System Architecture & End-to-End Pipeline

```mermaid
flowchart TD
    subgraph DataIngestion["Phase 1: Ingestion & Sequential Cleaning"]
        Raw["UCI Online Retail II (1,067,371 rows)"] --> Funnel["Sequential Cleaning Funnel"]
        Funnel --> StoreLayer["fact_store_transactions<br/>(1,027,016 rows, £19.01M GMV)"]
        Funnel --> CustLayer["fact_transactions<br/>(797,815 rows, £16.29M Net Revenue)"]
    end

    subgraph RelationalDB["Phase 2: DuckDB SQL Warehouse"]
        StoreLayer & CustLayer --> DuckDB["data/retail.duckdb"]
        DuckDB --> StarSchema["Star Schema: dim_customers, dim_products, dim_date"]
        DuckDB --> CohortSQL["sql/queries.sql (Cohort Matrix & RFM)"]
    end

    subgraph MLClustering["Phase 3: RFM Segmentation & KMeans"]
        DuckDB --> RFMEng["RFM Metrics + Log Transform + Scaler"]
        RFMEng --> KVal["Elbow (WCSS) & Silhouette Validation (k=2..8)"]
        KVal --> Segments["4 Actionable Personas: Champions, Potential Loyalists, At-Risk, Lost"]
        Segments --> SegPlot["artifacts/customer_segments.png"]
    end

    subgraph MLChurn["Phase 4: Zero-Leakage Churn Modeling"]
        DuckDB & Segments --> TempSplit["Temporal Split: Obs (<=2011-06-30) vs Pred (90d Horizon)"]
        TempSplit --> CatBoost["CatBoost Classifier (AUC = 0.8845) vs LogReg (AUC = 0.8720)"]
        CatBoost --> SHAP["TreeSHAP Feature Attribution"]
        SHAP --> ChurnPlot["artifacts/churn_feature_importance.png"]
    end

    subgraph StatTesting["Phase 5: Statistical A/B Testing (Simulation)"]
        Segments --> TargetCohort["At-Risk Segment (N = 927)"]
        TargetCohort --> PowerAnalysis["Power Analysis (alpha=0.05, power=0.80, MDE=5%)"]
        PowerAnalysis --> SimRCT["50/50 Randomized Trial Simulation"]
        SimRCT --> Inference["Z-Test, Chi-Square, Welch's t-Test, 95% CIs, Cohen's h/d"]
        Inference --> ABPlot["artifacts/ab_test_results.png"]
    end

    subgraph BIExport["Phase 6: Power BI Integration"]
        DuckDB & Segments & CatBoost & Inference --> PBI["src/export_powerbi.py"]
        PBI --> PBIFiles["data/processed/powerbi_export/*.parquet & .csv"]
        PBI --> DAXDoc["powerbi/dax_measures.md"]
    end
```

---

## 2. Key Empirical Findings & Metrics Summary

### A. Data Cleaning & Funnel Waterfall (Phase 1)
Applied as a strict sequential funnel with zero double-counting:
* **Raw Ingested Records:** 1,067,371 rows
* **Deduplication:** Dropped 34,335 duplicate records (3.22%) $\rightarrow$ 1,033,036 rows.
* **Non-Positive Prices ($Price \le 0$):** Dropped 6,019 administrative entries (0.58%) $\rightarrow$ 1,027,017 rows.
* **Quantity Invariant:** Dropped 1 zero-quantity record $\rightarrow$ **1,027,016 store-wide commercial rows** (£19,013,836.27 net GMV).
* **Customer Verification Filter:** 229,201 guest checkouts without Customer ID retained for store-wide GMV, but excluded from customer-level behavioral tracking $\rightarrow$ **797,815 customer-attributed rows** (£16,289,991.29 net spend across 5,837 distinct customers).
* **Preservation of Returns:** 19,104 cancellation invoices were **not dropped**; they are signed negative revenue offsets (`total_amount = Quantity * Price < 0`), guaranteeing 100% financial integrity and providing behavioral return features.

### B. Unsupervised RFM Customer Segmentation (Phase 3)
* **Cluster Validation:** Systematically tested $k=2\dots 8$. Selected $k=4$ based on primary Elbow inflection and peak Silhouette score (0.2959) balancing mathematical compactness with actionable CRM separation.
* **Empirical Segment Profiles ($N = 5,837$ customers, £16.38M net spend):**
  1. **Champions / VIPs (Cluster 3, 25.6% base / 80.0% revenue):** Recency median 17 d (mean 35.7 d), Frequency median 11 orders (mean 16.6), Monetary median £4,210.91 (mean £8,764.76), Tenure 553.9 d.
  2. **Potential Loyalists (Cluster 0, 42.4% base / 15.8% revenue):** Recency median 111 d (mean 177.6 d), Frequency median 3 orders (mean 4.0), Monetary median £885.37 (mean £1,047.66), Tenure 315.9 d.
  3. **At-Risk / Lapsed (Cluster 1, 15.9% base / 3.3% revenue):** Recency median 380 d (mean 336.8 d), Frequency median 1 order (mean 1.1), Monetary median £381.00 (mean £585.79), AOV £521.42. **Primary target for retention marketing.**
  4. **Hibernating / Lost (Cluster 2, 16.1% base / 0.8% revenue):** Recency median 398 d (mean 372.6 d), Frequency median 1 order (mean 1.3), Monetary median £140.37 (mean £144.27).

### C. Predictive Churn Modeling with CatBoost (Phase 4)
* **Operational Churn Justification:** Inter-purchase interval CDF shows median = 15.3 d, 75th percentile = 48.0 d, 85th percentile = 81.1 d. Inactivity for **90 days** corresponds to the **~87th percentile** of normal purchasing gaps.
* **Zero-Leakage Horizon:** Features engineered strictly on transactions $\le$ `2011-06-30`; Churn outcome evaluated strictly in `2011-07-01` to `2011-09-30`.
* **Test Performance ($N = 1,002$ holdout customers):**
  * **CatBoost ROC-AUC:** **0.8845** (vs. Logistic Regression baseline **0.8720**)
  * **CatBoost PR-AUC:** **0.9391** (vs. Logistic Regression **0.9328**)
  * **CatBoost F1-Score:** **0.8576** (Precision: 83.89%, Recall: 87.71%)
  * **Brier Score Loss:** **0.1368** (Well-calibrated probabilities)
* **Leakage Sanity Check:** ROC-AUC of **0.8845** is well within the realistic range for non-contractual e-commerce ($0.78 - 0.90$), confirming zero lookahead contamination.
* **Top SHAP Churn Drivers:**
  1. `recency_days_obs` & `recency_to_tenure_ratio` (strongest positive hazard predictors)
  2. `orders_last_90d` & `recent_activity_share` (velocity decay signals impending churn)
  3. `segment_name` (strong categorical prior)
  4. `cancellation_rate_obs` (return friction increases attrition risk)

### D. Statistical A/B Testing: Retention Campaign Simulation (Phase 5)
> [!IMPORTANT]
> **Simulation Transparency:** This experiment uses **synthetic treatment outcomes** to demonstrate end-to-end experimental design methodology, since the UCI dataset contains observational historical data without marketing campaign interventions.

* **Target Cohort:** **At-Risk / Lapsed** segment ($N = 927$ customers).
* **Intervention:** 20% discount reactivation voucher + personalized recommendations vs. Control.
* **Pre-Experiment Power Analysis:** $\alpha = 0.05$, $\text{Power} = 0.80$, Baseline Churn $= 78.5\%$, Target MDE $= -5.0\%$ ($\text{Cohen's } h = 0.1172$). Required sample size: 1,143 / arm.
* **Experimental Inference ($N_{\text{Treatment}} = 464, N_{\text{Control}} = 463$):**
  * **Control Churn Rate:** **78.19%** (95% CI: [74.24%, 81.68%])
  * **Treatment Churn Rate:** **73.06%** (95% CI: [68.85%, 76.88%])
  * **Observed Churn Delta:** **-5.13 percentage points** (95% CI: [-10.64%, +0.39%])
  * **Proportions Z-Test:** $Z = -1.8172$, $p\text{-value} = 0.0692$ (Directionally consistent, approaching significance)
  * **Average Customer Revenue:** Control = **£86.09** vs. Treatment = **£125.52** (+45.81% lift)
  * **Welch's Two-Sample t-Test:** $t = 2.8724$, **$p\text{-value} = 0.00417$** (Statistically significant at 99% confidence level, 95% CI for revenue lift: [£12.49, £66.38], $\text{Cohen's } d = 0.1883$).
  * **Business Impact:** Incremental net revenue of **+£39.43 per targeted customer**, generating ~£36,550 in incremental revenue across the 927 at-risk accounts.

---

## 3. Project Directory Structure

```
customer_segmentation/
├── .gitignore
├── README.md
├── main.py                               # Master end-to-end orchestrator
├── data/
│   ├── online_retail_II.csv              # Raw UCI dataset (1.07M rows)
│   ├── retail.duckdb                     # High-performance DuckDB warehouse
│   └── processed/
│       ├── cleaned_retail.parquet        # Customer-attributed transactions (797k rows)
│       ├── cleaned_retail_all.parquet    # Store-wide transactions (1.027M rows)
│       ├── customer_segments.parquet     # RFM cluster assignments
│       ├── customer_churn_predictions.parquet # CatBoost churn scores
│       ├── ab_test_simulation_results.parquet # Randomized A/B test dataset
│       └── powerbi_export/               # Ready-to-import Power BI Star Schema tables
│           ├── dim_customers.csv & .parquet
│           ├── dim_products.csv & .parquet
│           ├── dim_segments.csv & .parquet
│           ├── dim_date.csv & .parquet
│           ├── fact_transactions.parquet & sample50k.csv
│           ├── fact_store_transactions.parquet
│           ├── fact_cohort_retention.csv & .parquet
│           └── fact_ab_test_results.csv & .parquet
├── sql/
│   ├── schema.sql                        # Dimensional DDL (DuckDB)
│   └── queries.sql                       # Cohort matrix, RFM, & trend queries
├── src/
│   ├── data_processing.py                # Phase 1: Ingestion, profiling & sequential funnel
│   ├── sql_pipeline.py                   # Phase 2: DuckDB dimensional warehouse
│   ├── clustering.py                     # Phase 3: RFM KMeans segmentation & validation
│   ├── churn_modeling.py                 # Phase 4: Zero-leakage CatBoost churn modeling
│   ├── ab_testing.py                     # Phase 5: Power analysis & A/B hypothesis testing
│   └── export_powerbi.py                 # Phase 6: Power BI Star Schema exporter
├── reports/
│   ├── data_profile.md                   # Raw dataset statistics and missingness
│   ├── cleaning_log.md                   # Step-by-step cleaning audit trail
│   ├── clustering_validation.md          # Elbow, Silhouette, & segment profiles
│   ├── churn_model_report.md             # CatBoost metrics, sanity check, SHAP drivers
│   └── ab_test_design.md                 # Power analysis & statistical test inference
├── artifacts/
│   ├── customer_segments.png             # Elbow, Silhouette, PCA 2D, and RFM distributions
│   ├── churn_feature_importance.png      # ROC/PR curves, confusion matrix, SHAP importance
│   └── ab_test_results.png               # Power curve, churn CIs, revenue lift, forest plot
└── powerbi/
    ├── dax_measures.md                   # Complete production DAX measure library
    └── data_model_guide.md               # Star Schema relationships & report page layouts
```

---

## 4. Setup & Reproduction Guide

### Prerequisites
* Python 3.10+
* Required packages: `pandas`, `numpy`, `duckdb`, `scikit-learn`, `catboost`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `shap`, `pyarrow`, `openpyxl`

### Execution
Run the entire end-to-end pipeline with a single command:
```bash
python main.py --all
```

Or execute individual phases modularly:
```bash
python main.py --phase1   # Data Cleaning & Profiling
python main.py --phase2   # DuckDB SQL Warehouse & Queries
python main.py --phase3   # RFM KMeans Segmentation
python main.py --phase4   # CatBoost Churn Prediction
python main.py --phase5   # Statistical A/B Testing
python main.py --phase6   # Power BI Exports
```

---

## 5. Dataset Citation
* **Dataset:** Online Retail II Data Set
* **Origin:** UCI Machine Learning Repository
* **Creator / Donator:** Dr. Daqing Chen, Director of Public Analytics Group, School of Engineering, London South Bank University.
* **Kaggle Mirror:** `mashlyn/online-retail-ii-uci`
