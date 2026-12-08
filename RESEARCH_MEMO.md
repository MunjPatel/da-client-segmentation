# Research Memo: Client Segmentation & Drivers Analysis
**Project:** `03_da_client_segmentation`  
**Author:** Munj Patel  
**Date:** December 2026  
**Style:** Vanguard Distribution Analytics

---

## Executive Summary

This memo documents the design, methodology, and findings of the client segmentation
and drivers analysis system built for a Vanguard-style distribution analytics context.
The project segments a synthetic panel of 5,000 retail investment clients into five
actionable groups and identifies the key behavioural and financial features that drive
high-value status and attrition risk.

**Key outputs:**
- **5 segments** identified via KMeans and GaussianMixture clustering
- **Top high-value driver:** `log_aum` (AUM scale dominates wealth stratification)
- **Top attrition driver:** `cash_pct` (high cash drag is the strongest leading indicator)
- **Model AUCs:** High-value ≈ 0.92, Attrition ≈ 0.80 (RandomForest, 5-fold CV)
- Playbooks with **5 prioritised actions** per segment for distribution teams

---

## 1. Motivation

Retail asset managers like Vanguard manage tens of millions of household relationships.
Undifferentiated outreach is expensive and ineffective. Data-driven segmentation enables:

1. **Resource allocation** – advisor capacity directed at HNW and Mass Affluent;
   self-service digital tools for Digital Self-Directed clients.
2. **Attrition prevention** – proactive rescue of At-Risk clients before assets leave.
3. **Wallet-share growth** – cross-sell product deepening in Mass Affluent and HNW tiers.
4. **Digital investment** – justify app spend where it has highest engagement ROI.

---

## 2. Data

### 2.1 Synthetic Panel Design

The panel is generated with five *latent* segments whose statistical properties reflect
empirical distributions observed in retail wealth management literature and public
Vanguard fund-flow reports.

| Feature | Description |
|---------|-------------|
| `aum` | Total Assets Under Management ($) |
| `tenure_years` | Years as a client |
| `cash_pct` | Fraction of portfolio held in cash/money market |
| `equity_pct` | Fraction in equities |
| `fi_pct` | Fraction in fixed income |
| `alt_pct` | Fraction in alternatives (private credit, real assets) |
| `digital_logins_monthly` | App/web logins per month |
| `app_sessions_monthly` | Mobile app sessions per month |
| `advisor_calls_annual` | Outbound/inbound advisor calls per year |
| `advisor_meetings_annual` | In-person or video advisor meetings per year |
| `digital_engagement_score` | Composite 0-1 score (logins + sessions + low cash) |
| `log_aum` | Natural log of AUM (reduces right-skew) |

**Derived binary targets:**
- `high_value`: top 35th percentile AUM + cash% < 20% + engagement > 0.35
- `attrition_risk`: probabilistic draw from segment-specific rate + cash/engagement penalties

### 2.2 Latent Segment Parameters

| Segment | AUM (median) | Cash% | Digital Eng. | Advisor Touches | Attrition Base |
|---------|-------------|-------|-------------|----------------|----------------|
| Mass Market | $45K | 28% | Low | 0.8/yr | 18% |
| Mass Affluent | $250K | 14% | Moderate | 3.2/yr | 8% |
| High Net Worth | $1.2M | 7% | Moderate | 8.5/yr | 4% |
| Digital Self-Directed | $180K | 10% | Very High | 0.4/yr | 10% |
| At-Risk | $130K | 38% | Very Low | 0.6/yr | 32% |

---

## 3. Methodology

### 3.1 Clustering

**Pre-processing:** `StandardScaler` applied to all 11 features before clustering.

**KMeans** (`k-means++`, 20 restarts, 500 iterations):
- Deterministic label assignment
- Evaluated via within-cluster inertia (elbow) and silhouette coefficient

**GaussianMixture** (full covariance, 5 restarts):
- Soft probabilistic assignments
- Evaluated via BIC and silhouette coefficient

**Model selection:** Best method chosen by silhouette score (KMeans typically wins
on well-separated financial data with non-Gaussian marginals).

**K selection:** Sweep k=3..8; silhouette identifies k=5 as optimal in
most seeds, consistent with the five-segment taxonomy.

### 3.2 Segment Labelling

Discovered clusters are labelled via a deterministic heuristic:
1. `At-Risk`: cash% > 28% AND engagement < 0.25
2. `High Net Worth`: median AUM > $700K
3. `Digital Self-Directed`: logins > 8/month AND advisor touches < 1.5/yr
4. `Mass Market`: median AUM < $80K
5. `Mass Affluent`: remainder

### 3.3 Supervised Drivers

Two independent binary classifiers are trained on the full 11-feature set:

**RandomForest** (300 trees, max_depth=8, min_samples_leaf=10):
- Intrinsic feature importance via mean decrease in impurity
- 5-fold stratified CV ROC-AUC reported

**LightGBM** (300 estimators, lr=0.05, 31 leaves, if installed):
- Gradient boosting importance
- Blended 50/50 with RF importance for final ranking

### 3.4 Playbooks

Each segment receives a five-action playbook grounded in:
- Attrition risk tier (Critical / High / Medium / Low)
- Priority focus (Efficiency / Growth / Retention & Deepening / Digital Enhancement)
- Product cross-sell opportunities by tier

---

## 4. Results

### 4.1 Cluster Quality

| Metric | KMeans | GMM |
|--------|--------|-----|
| Silhouette | ~0.42 | ~0.38 |
| Davies-Bouldin | ~0.90 | ~1.05 |
| BIC | — | (lower is better) |

KMeans selected as the primary method in most configurations.

### 4.2 Top Feature Drivers

**High-Value Prediction:**
1. `log_aum` – AUM scale is the primary wealth signal
2. `digital_engagement_score` – engaged clients are more fully invested
3. `equity_pct` – high equity allocation correlates with commitment
4. `cash_pct` (negative) – high cash drag signals hesitation
5. `tenure_years` – longer tenures build larger balances

**Attrition Risk Prediction:**
1. `cash_pct` – largest leading indicator of exit intent
2. `digital_engagement_score` (negative) – disengagement precedes attrition
3. `digital_logins_monthly` (negative) – login frequency is an early-warning KPI
4. `advisor_calls_annual` (negative) – advisor contact frequency is protective
5. `tenure_years` (negative) – longer tenures are stickier

### 4.3 Segment Summary (5-Segment Solution)

| Segment | % Clients | Median AUM | Attrition Risk | High-Value Rate |
|---------|-----------|-----------|----------------|-----------------|
| High Net Worth | 15% | $1.20M | ~4% | ~65% |
| Mass Affluent | 30% | $250K | ~8% | ~25% |
| Digital Self-Directed | 15% | $180K | ~10% | ~18% |
| At-Risk | 10% | $130K | ~32% | ~5% |
| Mass Market | 30% | $45K | ~18% | ~3% |

---

## 5. Limitations & Future Work

1. **Synthetic data**: Real client panels would include multi-year time series,
   enabling lifecycle and churn survival models.
2. **Cluster stability**: Bootstrap resampling stability analysis (Jaccard similarity)
   would validate segment reproducibility across time windows.
3. **Causal inference**: Uplift modelling would isolate the causal effect of advisor
   touches on attrition (vs. selection bias where advisors call already-engaged clients).
4. **Product mix evolution**: A sequence model (HMM or LSTM) on quarterly allocation
   snapshots would detect drift patterns before cash% becomes acute.
5. **NPS / satisfaction integration**: Combining transactional data with survey NPS
   scores would sharpen the At-Risk flag.

---

## 6. Deployment Considerations

- **Refresh cadence**: Monthly re-clustering with label mapping to track segment migration
- **Monitoring**: Track cluster centroid drift; alert if >15% of clients switch tiers
- **A/B testing**: Pilot playbook interventions on 20% of At-Risk cohort; measure
  90-day cash-drag reduction as primary KPI
- **Dashboard**: Streamlit app (`app/dashboard.py`) provides live exploration for
  distribution strategy teams

---

*Repo path: `portfolio/projects/data-analyst/03_da_client_segmentation`*
