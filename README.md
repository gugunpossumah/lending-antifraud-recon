# Lending Anti-Fraud & Financial Reconciliation System (v2.0)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lending-antifraud-recon.streamlit.app/) [![CI](https://github.com/gugunpossumah/lending-antifraud-recon/actions/workflows/ci.yml/badge.svg)](https://github.com/gugunpossumah/lending-antifraud-recon/actions/workflows/ci.yml)

**Live Interactive Dashboard:** https://lending-antifraud-recon.streamlit.app/

End-to-end analytics engineering and risk control pipeline combining **SQLite SQL**, **Python (`pandas`, `scikit-learn`, `pytest`)**, and **Streamlit + Plotly** to reconcile approved loans against disbursements, score fraud risk without target leakage, and enforce balanced double-entry General Ledger (COA) postings. Designed for transparent, reproducible auditability from raw relational tables to interactive executive reporting.

---

## Executive Summary (Verified Key Metrics)

| Control Pillar | Key Metric | Verified Result (v2.0) |
| :--- | :--- | :--- |
| **Dataset Scope** | Customers / Applications / Transactions | **12,000** / **18,000** / **94,814** (`3.11%` / 373 observed fraud customers) |
| **Two-Way Reconciliation** | Approved Reconciled Rate | **95.22%** (`13,403 / 14,076` Approved applications) |
| **Unauthorized Detection** | Settled Disbursements Without Approval | **50** cases (`$360,746.76`) + **15** orphan failed attempts (`$133,951.13`) |
| **Recon-to-COA Tie-Out** | `Loan Disbursement (Success)` & `(Failed)` Diff | **$0.00** (`$141,371,117.39` settled / `$4,256,351.36` failed) |
| **General Ledger Control** | Balanced Double-Entry Postings (`Dr = Cr`) | **$218,953,143.82** (`91,935` trx; diff **$0.00**) |
| **GL Exception Quarantine** | `Pending GL Mapping (Unmapped)` / `Excluded` | **148** `Fee Adjustment` (`$10,720.42`) / **2,731** `Failed` (`$6,620,117.52`) |
| **Pre-Decision Fraud Model** | 5-Fold OOF (`10` pre-decision features) | ROC-AUC **0.6995** · PR-AUC **0.1026** · Recall@Top 5% **23.06%** · Lift **4.61x** |
| **Ongoing Monitoring Model** | 5-Fold OOF (`17` total features) | ROC-AUC **0.9069** · PR-AUC **0.4992** · Recall@Top 5% **63.27%** · Lift **12.65x** |
| **Automated QA Suite** | `python -m pytest -v` (`tests/test_pipeline.py`) | **7 / 7 passed** (PK uniqueness, tie-outs, GL balance, anti-leakage bounds) |

---

## Business Problem

Fintech lenders must continuously address three linked operational and financial control risks:

1. **Disbursement Reconciliation & Bypass Leakage:** Single-direction checks from approved loans to payouts miss unauthorized disbursements lacking an approval record, duplicate payouts, partial payouts, and unrecorded settlements.
2. **Leakage-Free Fraud Prioritization:** Credit risk and fraud signals span pre-decision underwriting attributes (shared devices/IPs, rapid repeats, loan-to-income spikes) and post-decision account activity (failed transactions, international spikes, drains). Mixing these without separation obscures real underwriting performance and invites target leakage.
3. **Double-Entry General Ledger (GL) Integrity:** Failed or non-settled transactions must never pollute posted GL balances, and unmapped transaction types must be quarantined for accounting review rather than forced into incorrect accounts.

---

## Data Governance & v1.0 → v2.0 Audit Rationale

Version 1.0 of this repository used the public Kaggle dataset ***Loan Application & Transaction: Fraud Detection*** by `prajwaldongre` (License: **CC0: Public Domain**, URL: https://www.kaggle.com/datasets/prajwaldongre/loan-application-and-transaction-fraud-detection).

An empirical audit of v1.0 surfaced two structural defects that invalidated realistic risk and accounting interpretation:

- **834x Unlinked Table Scale Mismatch:** Approved loan amounts and disbursement transaction volumes came from incompatible scales with no shared `application_id` foreign key, yielding **0% reconciled** loans.
- **100% Deterministic Target Leakage:** Every `Failed` transaction and every `Declined` application deterministically signaled the label. Removing those leaked columns collapsed v1.0's model **ROC-AUC from `0.9135` to `0.4618`**.

To preserve honest portfolio rigor, v2.0 replaces that dataset with a **deterministic (`random_seed=42`) relational synthetic fintech generator** (`src/01_generate_data.py` driven by `config/data_gen_config.yaml`). Key properties enforced by assertions and documented in [`docs/data_audit_profile.md`](docs/data_audit_profile.md):

- Exact `application_id` and `customer_id` foreign-key integrity with a **0.9768x** settled-to-approved scale ratio.
- Realistic, non-deterministic noise: `Failed` transactions span both fraud (`164`) and non-fraud (`2,567`) rows; `Declined` applications span both fraud (`129`) and non-fraud (`3,795`) rows.
- `is_fraud_customer` is omitted from raw CSVs; `target_fraud_label` is derived strictly in SQL from observed `app_fraud_flag` or `trx_fraud_flag`.
- Controlled edge cases embedded for accounting and audit testing (`50` unauthorized disbursements, `15` orphan failed attempts, `150` `Fee Adjustment` rows, retries, under-/over-disbursements, and pending loans).

---

## System Architecture

```text
config/data_gen_config.yaml
            │
            ▼
  src/01_generate_data.py  ──►  docs/data_audit_profile.md
            │
            ▼
      data/raw/*.csv  (loan_applications.csv, transactions.csv)
            │
            ▼
  src/02_run_pipeline.py  ◄──  sql/01_reconciliation.sql
   (SQLite + 5-Fold OOF        sql/02_fraud_features.sql
    RandomForest CV)           sql/03_coa_mapping.sql
            │                   (single source of truth)
            ▼
    data/processed/*
   (4 CSVs + model_metrics.json)
      │            │
      ▼            ▼
tests/test_    app.py
pipeline.py   (Streamlit + Plotly
 (pytest)      Interactive Dashboard)
```

---

## Data Dictionary & SQL Pipeline

### Raw Tables (`data/raw/`)

- **`loan_applications.csv` (`18,000` rows, `12,000` customers):** `application_id` (PK), `customer_id`, `apply_timestamp`, `loan_amount_requested`, `monthly_income`, `credit_score`, `debt_to_income_ratio`, `device_id`, `ip_address`, `loan_status` (`Approved` / `Declined`), `app_fraud_flag`.
- **`transactions.csv` (`94,814` rows):** `transaction_id` (PK), `application_id` (nullable FK for non-disbursement and orphan disbursement rows), `customer_id`, `trx_timestamp`, `transaction_type` (7 types), `transaction_amount`, `transaction_status` (`Success` / `Failed`), `is_international_transaction`, `device_used`, `ip_address`, `account_balance_after_transaction`, `trx_fraud_flag`.

### SQL Scripts (`sql/` — executed directly from disk)

- **[`sql/01_reconciliation.sql`](sql/01_reconciliation.sql):** Application-level two-way reconciliation (`LEFT JOIN` + `UNION ALL`) matching `Approved` loans against `Loan Disbursement` rows. Assigns `recon_id = COALESCE(application_id, 'ORPHAN_' || transaction_id)` so every unapproved or null-key disbursement is individually auditable, keeping intermediate sums unrounded for `$0.00` tie-out to the GL.
- **[`sql/02_fraud_features.sql`](sql/02_fraud_features.sql):** Customer-level feature mart using CTEs and SQL window functions (`LAG` + `julianday`). Separates **10 Pre-Decision features** (`f1`–`f10`: application volume, credit/income/DTI/LTI, shared device/IP customer counts, rapid repeats ≤24h, late-night apps 00:00–04:59) from **7 post-decision / ongoing monitoring features** (`f11`–`f17`: declined count, rejection rate, total trx, amount spike ratio, failed trx count, zero-balance drains, international trx count).
- **[`sql/03_coa_mapping.sql`](sql/03_coa_mapping.sql):** Automated double-entry COA mapping producing `debit_account`, `credit_account`, `total_debit`, `total_credit`, and fraud exposure per `transaction_type` × `transaction_status`. Classifies settled mapped entries as `Posted to GL`, unmapped settled types (`Fee Adjustment`) as `Pending GL Mapping (Unmapped)` with `$0.00` Dr/Cr, and all `Failed` rows as `Excluded from GL` with `$0.00` Dr/Cr.

---

## Key Findings & Model Evaluation

### 1. Fraud Model Comparison (5-Fold Stratified Out-of-Fold CV, `seed=42`)

Both variants share an identical `Pipeline(SimpleImputer(strategy="median") + RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42))` evaluated against **373 observed fraud customers (3.11%)** across **12,000 customers**:

| Model Variant | Features | ROC-AUC | PR-AUC | Recall @ Top 5% | Precision @ Top 5% | Lift @ Top 5% | F1 @ 0.50 | Top-4 Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Decision Underwriting** | 10 | **0.6995** | 0.1026 | 23.06% | 14.33% | 4.61x | 0.1502 | 51.69% |
| **Ongoing Account Monitoring** | 17 | **0.9069** | 0.4992 | 63.27% | 39.33% | 12.65x | 0.4035 | 68.76% |

- **Top Pre-Decision Drivers:** `f8_max_ip_shared_customers` (**14.51%**), `f6_loan_to_income_ratio` (**13.18%**), `f7_max_device_shared_customers` (**12.07%**), and `f4_min_credit_score` (**11.94%**).
- **Top Ongoing Monitoring Drivers:** `f15_failed_trx_count` (**42.25%**), `f17_intl_trx_count` (**16.79%**), `f8_max_ip_shared_customers` (**5.18%**), and `f6_loan_to_income_ratio` (**4.54%**).

#### Operational Threshold Trade-Off (`n=12,000`, `373` observed fraud customers)

| Model Variant | Score Rule | Flagged | % of Portfolio | Captured Frauds (TP) | Recall % | Precision % | False Alarms (FP) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-Decision (10 feat) | `>= 50` | 1,412 | 11.77% | 134 | 35.92% | 9.49% | 1,278 |
| Pre-Decision (10 feat) | `>= 60` | 626 | 5.22% | 89 | 23.86% | 14.22% | 537 |
| Pre-Decision (10 feat) | `>= 70` | 245 | 2.04% | 53 | 14.21% | 21.63% | 192 |
| Pre-Decision (10 feat) | `>= 80` | 76 | 0.63% | 19 | 5.09% | 25.00% | 57 |
| Ongoing Monitoring (17 feat) | `>= 50` | 1,000 | 8.33% | 277 | 74.26% | 27.70% | 723 |
| Ongoing Monitoring (17 feat) | `>= 60` | 695 | 5.79% | 246 | 65.95% | 35.40% | 449 |
| Ongoing Monitoring (17 feat) | `>= 70` | 407 | 3.39% | 200 | 53.62% | 49.14% | 207 |
| Ongoing Monitoring (17 feat) | `>= 80` | 228 | 1.90% | 142 | 38.07% | 62.28% | 86 |

### 2. Application-Level Two-Way Reconciliation (`14,141` rows)

| Reconciliation Status | Count | Approved (USD) | Settled Disb (USD) | Variance (USD) |
| :--- | ---: | ---: | ---: | ---: |
| Reconciled | 13,197 | $135,550,187.07 | $135,550,187.07 | $0.00 |
| Reconciled (With Prior Failed Retry) | 206 | $2,147,837.05 | $2,147,837.05 | $0.00 |
| Unrecorded / Pending Disbursement | 245 | $2,581,106.14 | $0.00 | $2,581,106.14 |
| Under-Disbursement | 185 | $1,878,918.15 | $1,559,936.98 | $318,981.17 |
| Disbursement Failed (Re-trigger Required) | 134 | $1,448,320.88 | $0.00 | $1,448,320.88 |
| Over-Disbursement | 109 | $1,116,312.35 | $1,752,409.53 | -$636,097.18 |
| Unauthorized Disbursement (No Approval) | 50 | $0.00 | $360,746.76 | -$360,746.76 |
| Orphan Failed Disbursement (No Approval) | 15 | $0.00 | $0.00 | $0.00 |
| **Total** | **14,141** | **$144,722,681.64** | **$141,371,117.39** | **$3,351,564.25** |

### 3. Double-Entry COA & Fraud Exposure Summary (`94,814` trx, `$225,583,981.76`)

| GL Posting Status | Transactions | Nominal (USD) | Total Debit (USD) | Total Credit (USD) | Flagged Fraud Trx | Fraud Exposure (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Posted to GL** (`Success`, mapped) | 91,935 | $218,953,143.82 | $218,953,143.82 | $218,953,143.82 | 445 | $1,201,471.90 |
| **Pending GL Mapping (Unmapped)** (`Fee Adjustment`) | 148 | $10,720.42 | $0.00 | $0.00 | 1 | $106.94 |
| **Excluded from GL** (`Failed`) | 2,731 | $6,620,117.52 | $0.00 | $0.00 | 164 | $247,771.19 |
| **Total** | **94,814** | **$225,583,981.76** | **$218,953,143.82** | **$218,953,143.82** | **610** | **$1,449,350.03** |

- **Exact Tie-Outs:** `Posted to GL` balances with **$0.00** Dr–Cr difference; `Loan Disbursement (Success)` (`$141,371,117.39`) and `(Failed)` (`$4,256,351.36`) tie out to `summary_reconciliation.csv` to **$0.00**.

---

## Actionable Business Recommendations

1. **Enforce Mandatory Approval Foreign Keys on Payout Rails:** Immediately investigate the **50 `Unauthorized Disbursement` cases (`$360,746.76`)** and **15 orphan failed attempts (`$133,951.13`)**, then block any disbursement API call lacking a valid `Approved` `application_id` plus idempotency controls to prevent the **109 `Over-Disbursement` cases (`$636,097.18` overpaid; variance `-$636,097.18`)**.
2. **Deploy Tiered Dual-Stage Fraud Queues:** Route new applicants using the Pre-Decision model (top 5% captures **23.06%** of observed fraud at **4.61x** lift, led by shared IP/device clusters and loan-to-income spikes) for step-up KYC, and continuously monitor active accounts with the Ongoing model (top 5% captures **63.27%** at **12.65x** lift, triggered by failed-transaction velocity and international spikes).
3. **Close GL Suspense & Payout Settlement Backlogs:** Define formal accounting rules for the **148 `Fee Adjustment` rows (`$10,720.42`)** quarantined under `Pending GL Mapping (Unmapped)`, and prioritize clearing the **245 `Unrecorded / Pending Disbursement` loans (`$2,581,106.14`)** and **134 `Disbursement Failed` loans (`$1,448,320.88`)** before period close.

---

## Limitations & Honest Methodological Notes

- **Synthetic Data Scope:** All records are generated deterministically (`seed=42`) to validate reconciliation controls, double-entry accounting logic, and leak-free evaluation workflows. Metrics demonstrate methodology rather than live production loss rates or portfolio performance.
- **Full-Window Network Features:** Shared device (`f7_max_device_shared_customers`) and shared IP (`f8_max_ip_shared_customers`) counts in `sql/02_fraud_features.sql` are computed across the full 12-month `loan_applications` table rather than strict point-in-time rolling windows. Production deployment should restrict graph counts strictly to prior timestamps to prevent subtle temporal leakage.
- **Validation Strategy:** Five-fold Stratified K-Fold CV is appropriate for static benchmark testing here, whereas live underwriting systems should adopt out-of-time (chronological train/validation/test) splits to capture concept drift.

---

## Dashboard Screenshots

| Tab 1 — Anti-Fraud Risk Scoring | Tab 2 — Two-Way Reconciliation |
| :---: | :---: |
| ![Anti-Fraud Risk Scoring](docs/screenshots/tab1_fraud_scoring.png) | ![Two-Way Disbursement Reconciliation](docs/screenshots/tab2_reconciliation.png) |

| Tab 3 — COA Journal Mapping & Fraud Exposure | Tab 4 — Customer & Application Audit Lookup |
| :---: | :---: |
| ![COA Journal Mapping & Fraud Exposure](docs/screenshots/tab3_coa_exposure.png) | ![Customer & Application Audit Lookup](docs/screenshots/tab4_customer_lookup.png) |

---

## Repository Structure

```text
lending-antifraud-recon/
├── .github/
│   └── workflows/
│       └── ci.yml                     # GitHub Actions CI: generate, pipeline, pytest & AppTest
├── config/
│   └── data_gen_config.yaml           # Seed, population, fraud DGP & anti-leakage guardrails
├── data/
│   ├── raw/                           # Generated locally (gitignored)
│   │   ├── loan_applications.csv
│   │   └── transactions.csv
│   └── processed/                     # Tracked outputs consumed by app.py & pytest
│       ├── summary_reconciliation.csv
│       ├── summary_coa_mapping.csv
│       ├── summary_customer_fraud_scores.csv
│       ├── summary_feature_importance.csv
│       └── model_metrics.json
├── docs/
│   ├── data_audit_profile.md          # Milestone 1 synthetic data audit report
│   └── screenshots/                   # Dashboard captures for README
├── sql/
│   ├── 01_reconciliation.sql          # Two-way application-level reconciliation
│   ├── 02_fraud_features.sql          # 10 Pre-Decision + 7 Ongoing features
│   └── 03_coa_mapping.sql             # Double-entry GL mapping & exception quarantine
├── src/
│   ├── 01_generate_data.py            # Deterministic relational synthetic data generator
│   └── 02_run_pipeline.py             # SQLite loader, SQL runner, 5-Fold OOF ML & exporter
├── tests/
│   └── test_pipeline.py               # Automated pytest data quality & accounting suite
├── app.py                             # Streamlit + Plotly dashboard (zero hardcoded metrics)
├── requirements.txt                   # Python dependencies
├── LICENSE
└── README.md
```

---

## How to Reproduce Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate deterministic raw dataset & data audit profile (seed=42)
python src/01_generate_data.py

# 3. Load SQLite, execute sql/*.sql, train 5-fold OOF models, export data/processed/*
python src/02_run_pipeline.py

# 4. Run automated quality, accounting tie-out, and anti-leakage tests
python -m pytest -v

# 5. Launch the interactive dashboard
streamlit run app.py
```
