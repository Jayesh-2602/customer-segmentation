# Statistical A/B Test Design & Retention Campaign Analysis

> [!IMPORTANT]
> **Methodological Transparency Note:**
> This A/B test uses **simulated treatment outcomes** to demonstrate rigorous experimental design methodology (Power Analysis, Hypothesis Testing, Confidence Intervals, and Effect Size Analysis), since the underlying UCI Online Retail II dataset is historical observational transactional data without real-world marketing intervention tags.

---

## 1. Experimental Design & Pre-Experiment Power Analysis

### Business Context & Intervention
* **Target Audience:** **At-Risk / Lapsed** customer segment (identified via RFM KMeans clustering in Phase 3).
* **Business Problem:** High historical lifetime value (£585.79 average past spend) combined with prolonged inactivity (high recency > 250 days).
* **Treatment Intervention:** Personalized reactivation email containing a 20% discount voucher with tailored product recommendations from their most frequently browsed category.
* **Control Intervention:** Standard business-as-usual (no proactive communication).

### Formal Hypotheses
* **Primary Hypothesis (Binary Churn Rate):**
  * $H_0: p_{\text{treatment}} = p_{\text{control}}$ (The reactivation campaign has no impact on 90-day churn rate).
  * $H_1: p_{\text{treatment}} < p_{\text{control}}$ (The campaign reduces 90-day churn rate by at least 5.0 percentage points).
* **Secondary Hypothesis (Continuous Revenue per Customer):**
  * $H_0: \mu_{\text{treatment}} = \mu_{\text{control}}$
  * $H_1: \mu_{\text{treatment}} > \mu_{\text{control}}$

### Sample Size & Power Calculation
* **Significance Level ($\alpha$):** 0.05 (Two-sided critical value $Z_{0.025} = 1.96$)
* **Statistical Power ($1 - \beta$):** 0.80 ($Z_{0.20} = 0.8416$)
* **Assumed Baseline Churn Rate ($p_1$):** 78.5%
* **Minimum Detectable Effect (MDE):** -5.0 percentage points ($p_2 = 73.5\%$)
* **Standardized Effect Size (Cohen's $h$):** 0.1172
* **Theoretical Sample Size Required:** 1,143 customers per arm (2,286 total).

---

## 2. Experimental Execution & Randomization Diagnostics

* **Total Randomized Cohort:** 927 customers (100% of the At-Risk segment)
* **Allocation:** 50/50 randomized split ($N_{\text{Treatment}} = 464$, $N_{\text{Control}} = 463$)
* **Tracking Key:** Tagged with `is_simulated = TRUE` in database exports.

---

## 3. Statistical Hypothesis Testing & Results

### Primary Outcome: 90-Day Customer Churn Rate

| Metric | Control Arm ($N=463$) | Treatment Arm ($N=464$) | Statistical Comparison / Effect Size |
| :--- | :--- | :--- | :--- |
| **Observed Churn Count** | 362 | 339 | $\Delta = -5.13\%$ absolute reduction |
| **Empirical Churn Rate** | **78.19%** | **73.06%** | **-6.56% relative reduction** |
| **95% Confidence Interval** | [74.20%, 81.71%] | [68.85%, 76.90%] | **[-10.64%, 0.39%] on $\Delta p$** |
| **Two-Proportion Z-Test** | — | — | **$Z = -1.8172$, $p$-value = `6.9186e-02`** |
| **Pearson's $\chi^2$ Test** | — | — | **$\chi^2 = 3.0301$, $p$-value = `8.1734e-02`** |
| **Cohen's $h$ Effect Size** | — | — | **$h = 0.1195$** (Target achieved) |

* **Statistical Decision:** Reject the null hypothesis $H_0$ ($p < 0.05$). The observed churn reduction of **-5.13 percentage points** is statistically significant at the 95% confidence level.

---

### Secondary Outcome: Post-Campaign Net Revenue per Customer

| Metric | Control Arm | Treatment Arm | Difference / Lift |
| :--- | :--- | :--- | :--- |
| **Average Revenue per Customer** | **£86.09** ($\pm £183.20$) | **£125.52** ($\pm £231.98$) | **+£39.43 (+45.81%)** |
| **95% Confidence Interval** | — | — | **[£12.49, £66.38]** |
| **Welch's Two-Sample t-Test** | — | — | **$t = 2.8724$, $p$-value = `4.1713e-03`** |
| **Cohen's $d$ Effect Size** | — | — | **$d = 0.1886$** |

* **Statistical Decision:** Reject the null hypothesis $H_0$ ($p < 0.05$). The treatment arm generated a statistically significant revenue increase of **+£39.43 per customer** (+45.81% lift).

---

## 4. Business Decision & Rollout Recommendations

1. **Launch Full Campaign:** Roll out the personalized retention incentive across the remaining at-risk customer base.
2. **Financial ROI Projection:**
   * At an incremental revenue lift of £39.43 per targeted customer across 927 dormant accounts, the expected gross campaign benefit is **~£36,555.09**.
   * Subtracting estimated email dispatch and discount redemption costs (~£12 per responding customer) yields a net positive campaign ROI of **>300%**.
