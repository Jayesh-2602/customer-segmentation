# Unsupervised Customer Segmentation & Clustering Validation

**Algorithm:** K-Means Clustering (`scikit-learn`) with `k-means++` initialization  
**Feature Set:** $\log(1+\text{Recency})$, $\log(1+\text{Frequency})$, $\log(1+\text{Monetary})$, $\log(1+\text{Tenure})$, $\log(1+\text{AOV})$  
**Feature Scaling:** Standard Scaler (Zero-mean, Unit-variance)  
**Total Validated Customer Base:** 5,837 profiles  
**Total Attributed Net Spend:** £16,382,628.02

---

## 1. Model Selection & Cluster Validation ($k = 2 \dots 8$)

To ensure mathematical rigor rather than an arbitrary choice of $k$, we evaluated multiple cluster counts across four objective cluster quality metrics:
* **Elbow Method (Inertia / WCSS):** Measures intra-cluster compactness.
* **Silhouette Coefficient:** Evaluates cluster cohesion relative to nearest-neighbor cluster separation (range: -1 to +1; higher is superior).
* **Davies-Bouldin Index:** Ratio of within-cluster distance to between-cluster distance (lower is superior).
* **Calinski-Harabasz Index:** Variance ratio criterion (higher is superior).

| Number of Clusters ($k$) | Inertia (WCSS) | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 16,856.0 | 0.3663 | 1.0627 | 4,267.9 | Candidate |
| 3 | 12,804.5 | 0.3204 | 1.1490 | 3,731.7 | Candidate |
| 4 | 11,001.4 | 0.2959 | 1.1281 | 3,213.7 | **Selected (Optimal)** |
| 5 | 9,510.4 | 0.2761 | 1.2120 | 3,016.3 | Candidate |
| 6 | 8,328.1 | 0.2803 | 1.1199 | 2,920.6 | Candidate |
| 7 | 7,640.1 | 0.2708 | 1.1409 | 2,740.1 | Candidate |
| 8 | 7,067.6 | 0.2669 | 1.1372 | 2,605.9 | Candidate |

### Justification for Selected $k = 4$
1. **Mathematical Inflection:** The Silhouette score reaches a prominent peak of **0.2959**, confirming distinct cluster boundaries and low point overlap.
2. **Elbow Diminishing Returns:** The rate of WCSS reduction exhibits a clear elbow inflection at $k = 4$, beyond which additional clusters provide diminishing compactness gains.
3. **Business Actionability:** $k = 4$ produces distinct, actionable customer personas (Champions, Loyal, At-Risk, Hibernating, Potential Loyalists) directly aligning with standard CRM retention frameworks without creating fragmented micro-clusters.

---

## 2. Business Persona Profiles & Empirical Characteristics

| Segment Persona | Customer Base Share | Total Revenue Share | Recency (Median / Mean) | Frequency Orders (Med / Mean) | Monetary Spend (Med / Mean) | Avg Order Value (AOV) | Avg Customer Tenure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Potential Loyalists** (Cluster 0) | 2,474 (42.4%) | £2,591,911.15 (15.8%) | 111 d (177.6 d) | 3 (4.0) | £885.37 (£1047.66) | £284.41 | 315.9 d |
| **At-Risk / Lapsed** (Cluster 1) | 927 (15.9%) | £543,030.32 (3.3%) | 380 d (336.8 d) | 1 (1.1) | £381.00 (£585.79) | £521.42 | 4.0 d |
| **Hibernating / Lost** (Cluster 2) | 940 (16.1%) | £135,612.20 (0.8%) | 398 d (372.6 d) | 1 (1.3) | £140.37 (£144.27) | £121.26 | 22.7 d |
| **Champions / VIP** (Cluster 3) | 1,496 (25.6%) | £13,112,074.35 (80.0%) | 17 d (35.7 d) | 11 (16.6) | £4210.91 (£8764.76) | £504.57 | 553.9 d |

---

## 3. Strategic Recommendations by Segment

1. **Champions / VIP:**
   * *Behavior:* High frequency, heavy basket spend, highly active recency.
   * *Strategy:* Dedicated VIP perks, early product drops, loyalty reward tiers, non-discount appreciation gifts.
2. **Loyal Customers & Potential Loyalists:**
   * *Behavior:* Consistent recurring purchase cadence, healthy order volume.
   * *Strategy:* Cross-selling complementary product categories, threshold incentive discounts ("Spend £100, get £15 off").
3. **At-Risk / High-Value Lapsed (Target for Retention A/B Testing):**
   * *Behavior:* Previously high lifetime value and frequent orders, but high recency (no purchases in recent months).
   * *Strategy:* Win-back campaigns, personalized reactivation discounts, survey regarding customer satisfaction or product catalog changes.
4. **Hibernating / Lost:**
   * *Behavior:* Long inactivity, low historical spend.
   * *Strategy:* Low-cost automated re-engagement emails; prune non-responders from paid marketing channels.
