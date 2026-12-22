# Synthetic Lending & Anti-Fraud Data Audit Profile (v2.0)

Generated deterministically by `src/01_generate_data.py` with `config/data_gen_config.yaml` (`random_seed=42`, `currency=USD`).

## 1. Dataset Summary

| Metric | Value |
| :--- | ---: |
| Unique Customers | 12,000 |
| Loan Applications (`loan_applications.csv`) | 18,000 |
| Approved Applications | 14,076 (78.20%) |
| Declined Applications | 3,924 (21.80%) |
| Transactions (`transactions.csv`) | 94,814 |
| Fraud Customers (`is_fraud_customer = 1`) | 373 (3.11%) |
| Applications Date Range | `2025-01-01 01:42:12` to `2025-12-31 23:37:46` |
| Transactions Date Range | `2025-01-01 00:01:08` to `2025-12-31 23:59:59` |
| Duplicate Primary Keys (`application_id`, `transaction_id`) | 0 (Verified) |
| Non-null `application_id` FK Integrity | 100% matched with matching `customer_id` (Verified) |

## 2. Scale & Reconciliation Preview

Comparing approved loan principal against settled `Loan Disbursement` volume (resolving v1.0's 834x unlinked table mismatch):

| Metric | Amount (USD) / Ratio |
| :--- | ---: |
| Total Approved Loan Amount | $144,722,681.64 |
| Total Settled Disbursement Amount (`Success`) | $141,371,117.39 |
| Total Failed Disbursement Attempt Amount (`Failed`) | $4,256,351.36 |
| Net Principal Variance (Approved − Settled) | $3,351,564.25 |
| Settled / Approved Ratio | 0.9768x |

### Disbursement Scenario Distribution

| Scenario | Count | Share of Approved (%) | Notes |
| :--- | ---: | ---: | :--- |
| Reconciled | 13,197 | 93.76% | 1 `Success` matching approved amount |
| Reconciled with Prior Failed Retry | 206 | 1.46% | 1 `Failed` + 1 `Success` matching approved amount |
| Unrecorded / Pending Disbursement | 245 | 1.74% | Approved, 0 disbursement rows |
| Under-Disbursement | 185 | 1.31% | `Success` = 70%–95% of approved amount |
| Over-Disbursement | 109 | 0.77% | Duplicate or 105%–130% excess disbursement |
| Disbursement Failed Only | 134 | 0.95% | 1–2 `Failed` rows, 0 `Success` |
| Unauthorized Disbursement (No Approved Loan) | 50 | — | `NULL` `application_id`, `Success` (9 fraud / 41 non-fraud) |
| Orphan Failed Disbursement (No Approved Loan) | 15 | — | `NULL` `application_id`, `Failed` (0 fraud / 15 non-fraud) |

## 3. Anti-Leakage Verification

| Check | Empirical Value | Guardrail | Status |
| :--- | ---: | :--- | :--- |
| Overall Customer Fraud Rate | 3.11% | 3.00%–3.50% | PASS |
| Customer Fraud Rate given `failed_trx > 0` | 13.15% (290 / 2,206) | 10.00%–55.00% (never 100%) | PASS |
| Customer Fraud Rate given `declined_apps > 0` | 4.53% (152 / 3,356) | > 0.00% (never 0%) | PASS |
| Transaction `Failed` Rate (Non-Fraud Customers) | 2.35% | 1.50%–3.50% | PASS |
| Transaction `Failed` Rate (Fraud Customers) | 19.08% | 15.00%–25.00% | PASS |
| `Failed` Rows (`trx_fraud_flag` 0 / 1) | 2,567 / 164 | Both > 0 | PASS |
| `Declined` Apps (`app_fraud_flag` 0 / 1) | 3,795 / 129 | Both > 0 | PASS |
| Max Single Binary Feature Fraud Purity | 13.23% (`shared_device_cluster`) | < 100.00% | PASS |

### Pre-Decision Behavioral & Credit Signal Lift

| Pre-Decision Signal | Customers Flagged | Population Share | Fraud Rate (Signal=1) | Fraud Rate (Signal=0) | Lift vs Baseline | Pearson r |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_device_cluster` | 635 | 5.29% | 13.23% | 2.54% | 4.26x | 0.1378 |
| `shared_ip_burst` | 710 | 5.92% | 12.96% | 2.49% | 4.17x | 0.1423 |
| `high_lti_spike` | 844 | 7.03% | 8.41% | 2.71% | 2.71x | 0.0841 |
| `low_credit_high_dti` | 897 | 7.47% | 6.47% | 2.84% | 2.08x | 0.0550 |
| `rapid_repeat_app` | 1,388 | 11.57% | 8.07% | 2.46% | 2.60x | 0.1034 |
| `late_night_app` | 1,658 | 13.82% | 6.27% | 2.60% | 2.02x | 0.0730 |

## 4. Transaction Type & Status Breakdown

Confirms `150` `Fee Adjustment` rows exist for intentionally unmapped COA exception testing, and `Failed` rows span both fraud and non-fraud accounts.

| Transaction Type | Status | Rows | Total Amount (USD) | `trx_fraud_flag = 1` | Non-Fraud Cust Rows | Fraud Cust Rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Bill Payment | Failed | 431 | $131,718.28 | 26 | 329 | 102 |
| Bill Payment | Success | 14,132 | $4,118,653.19 | 70 | 13,776 | 356 |
| Card Payment | Failed | 445 | $194,548.31 | 27 | 337 | 108 |
| Card Payment | Success | 14,058 | $6,016,261.29 | 67 | 13,727 | 331 |
| Deposit | Failed | 488 | $1,203,377.37 | 36 | 370 | 118 |
| Deposit | Success | 15,243 | $37,046,341.02 | 64 | 14,886 | 357 |
| EMI Payment | Failed | 556 | $425,223.96 | 44 | 428 | 128 |
| EMI Payment | Success | 20,890 | $16,220,364.06 | 102 | 20,335 | 555 |
| Fee Adjustment | Failed | 2 | $175.52 | 0 | 2 | 0 |
| Fee Adjustment | Success | 148 | $10,720.42 | 1 | 141 | 7 |
| Fund Transfer | Failed | 406 | $408,722.72 | 26 | 299 | 107 |
| Fund Transfer | Success | 13,813 | $14,180,406.87 | 54 | 13,464 | 349 |
| Loan Disbursement | Failed | 403 | $4,256,351.36 | 5 | 391 | 12 |
| Loan Disbursement | Success | 13,799 | $141,371,117.39 | 88 | 13,316 | 483 |
