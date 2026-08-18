# Power BI DAX Measures Reference Guide

**Project:** Customer Analytics Platform (Segmentation, Churn & Retention A/B Testing)  
**Target Engine:** Microsoft Power BI Desktop / Analysis Services  
**Data Model Pattern:** Dimensional Star Schema

---

## 1. Core Financial & Transaction Measures

### `Total Net Revenue`
```dax
Total Net Revenue = 
SUM(fact_transactions[total_amount])
```

### `Gross Revenue`
```dax
Gross Revenue = 
CALCULATE(
    SUM(fact_transactions[total_amount]),
    fact_transactions[is_cancellation] = FALSE()
)
```

### `Return Amount (£)`
```dax
Return Amount = 
CALCULATE(
    ABS(SUM(fact_transactions[total_amount])),
    fact_transactions[is_cancellation] = TRUE()
)
```

### `Total Orders`
```dax
Total Orders = 
DISTINCTCOUNT(fact_transactions[invoice_no])
```

### `Valid Purchase Orders`
```dax
Valid Orders = 
CALCULATE(
    DISTINCTCOUNT(fact_transactions[invoice_no]),
    fact_transactions[is_cancellation] = FALSE()
)
```

### `Average Order Value (AOV)`
```dax
Average Order Value = 
DIVIDE([Total Net Revenue], [Valid Orders], 0)
```

### `Return Rate (% of Revenue)`
```dax
Return Rate % = 
DIVIDE([Return Amount], [Gross Revenue], 0)
```

---

## 2. Customer Segmentation & Lifetime Value Measures

### `Total Unique Customers`
```dax
Total Customers = 
DISTINCTCOUNT(dim_customers[customer_id])
```

### `Average Customer LTV`
```dax
Average Customer LTV = 
AVERAGEX(
    dim_customers,
    dim_customers[lifetime_net_revenue]
)
```

### `Champions Customer Count`
```dax
Champions Customers = 
CALCULATE(
    [Total Customers],
    dim_customers[segment_name] = "Champions / VIP"
)
```

### `At-Risk Customer Count`
```dax
At-Risk Customers = 
CALCULATE(
    [Total Customers],
    dim_customers[segment_name] = "At-Risk / Lapsed"
)
```

### `Segment Revenue Contribution %`
```dax
Segment Revenue Share % = 
DIVIDE(
    [Total Net Revenue],
    CALCULATE([Total Net Revenue], ALL(dim_segments)),
    0
)
```

---

## 3. Churn Prediction & Risk Analytics Measures

### `High Risk Churn Customers`
```dax
High Risk Customers = 
CALCULATE(
    [Total Customers],
    dim_customers[churn_risk_tier] = "High Risk"
)
```

### `Average Predicted Churn Probability`
```dax
Average Churn Probability = 
AVERAGE(dim_customers[churn_probability])
```

### `At-Risk Pipeline Net Spend (£)`
```dax
At-Risk Pipeline Spend = 
CALCULATE(
    SUM(dim_customers[lifetime_net_revenue]),
    dim_customers[churn_risk_tier] = "High Risk"
)
```

---

## 4. Monthly Cohort Retention Measures

### `Cohort Initial Base Size`
```dax
Cohort Initial Size = 
MAX(fact_cohort_retention[cohort_initial_size])
```

### `Cohort Active Customers`
```dax
Cohort Active Customers = 
SUM(fact_cohort_retention[active_customers])
```

### `Cohort Retention Rate %`
```dax
Cohort Retention % = 
DIVIDE(
    SUM(fact_cohort_retention[active_customers]),
    MAX(fact_cohort_retention[cohort_initial_size]),
    0
)
```

---

## 5. Statistical A/B Testing & Experimentation Measures

### `Control Variant Customers`
```dax
Control Customers = 
CALCULATE(
    DISTINCTCOUNT(fact_ab_test_results[customer_id]),
    fact_ab_test_results[variant] = "Control"
)
```

### `Treatment Variant Customers`
```dax
Treatment Customers = 
CALCULATE(
    DISTINCTCOUNT(fact_ab_test_results[customer_id]),
    fact_ab_test_results[variant] = "Treatment"
)
```

### `Control Churn Rate %`
```dax
Control Churn Rate % = 
DIVIDE(
    CALCULATE(SUM(fact_ab_test_results[simulated_churn]), fact_ab_test_results[variant] = "Control"),
    [Control Customers],
    0
)
```

### `Treatment Churn Rate %`
```dax
Treatment Churn Rate % = 
DIVIDE(
    CALCULATE(SUM(fact_ab_test_results[simulated_churn]), fact_ab_test_results[variant] = "Treatment"),
    [Treatment Customers],
    0
)
```

### `Absolute Churn Reduction (Delta %)`
```dax
Absolute Churn Delta % = 
[Treatment Churn Rate %] - [Control Churn Rate %]
```

### `Relative Churn Lift %`
```dax
Relative Churn Lift % = 
DIVIDE([Absolute Churn Delta %], [Control Churn Rate %], 0)
```

### `Control Average Post-Campaign Spend`
```dax
Control Avg Spend = 
CALCULATE(
    AVERAGE(fact_ab_test_results[post_campaign_revenue]),
    fact_ab_test_results[variant] = "Control"
)
```

### `Treatment Average Post-Campaign Spend`
```dax
Treatment Avg Spend = 
CALCULATE(
    AVERAGE(fact_ab_test_results[post_campaign_revenue]),
    fact_ab_test_results[variant] = "Treatment"
)
```

### `Incremental Revenue Lift (£)`
```dax
Incremental Revenue Lift = 
[Treatment Avg Spend] - [Control Avg Spend]
```
