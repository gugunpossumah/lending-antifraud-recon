-- ============================================================================
-- 02_fraud_features.sql
-- Customer-Level Fraud Feature Mart (Pre-Decision vs. Ongoing Monitoring)
-- Produces 10 Pre-Decision application/network features + 7 post-decision /
-- ongoing account behavior features + observed fraud labels.
-- Compatibility: SQLite 3.35+ (window functions + julianday / strftime)
-- ============================================================================

WITH device_sharing AS (
    SELECT
        device_id,
        COUNT(DISTINCT customer_id) AS device_shared_customers
    FROM loan_applications
    WHERE device_id IS NOT NULL
    GROUP BY device_id
),
ip_sharing AS (
    SELECT
        ip_address,
        COUNT(DISTINCT customer_id) AS ip_shared_customers
    FROM loan_applications
    WHERE ip_address IS NOT NULL
    GROUP BY ip_address
),
app_enriched AS (
    SELECT
        a.application_id,
        a.customer_id,
        a.apply_timestamp,
        a.loan_amount_requested,
        a.monthly_income,
        a.credit_score,
        a.debt_to_income_ratio,
        a.loan_status,
        a.app_fraud_flag,
        ds.device_shared_customers,
        ips.ip_shared_customers,
        LAG(a.apply_timestamp) OVER (
            PARTITION BY a.customer_id
            ORDER BY a.apply_timestamp, a.application_id
        ) AS prev_apply_timestamp
    FROM loan_applications a
    LEFT JOIN device_sharing ds
        ON a.device_id = ds.device_id
    LEFT JOIN ip_sharing ips
        ON a.ip_address = ips.ip_address
),
customer_app_features AS (
    SELECT
        customer_id,
        -- Pre-decision application & network features (f1-f10)
        COUNT(application_id) AS f1_total_loan_apps,
        ROUND(MAX(loan_amount_requested), 2) AS f2_max_loan_requested,
        ROUND(AVG(monthly_income), 2) AS f3_avg_monthly_income,
        MIN(credit_score) AS f4_min_credit_score,
        ROUND(MAX(debt_to_income_ratio), 4) AS f5_max_dti_ratio,
        ROUND(
            CAST(MAX(loan_amount_requested) AS REAL) / NULLIF(AVG(monthly_income), 0),
            4
        ) AS f6_loan_to_income_ratio,
        COALESCE(MAX(device_shared_customers), 1) AS f7_max_device_shared_customers,
        COALESCE(MAX(ip_shared_customers), 1) AS f8_max_ip_shared_customers,
        SUM(
            CASE
                WHEN prev_apply_timestamp IS NOT NULL
                 AND (julianday(apply_timestamp) - julianday(prev_apply_timestamp)) * 24.0 <= 24.0
                THEN 1
                ELSE 0
            END
        ) AS f9_rapid_repeat_apps_24h,
        SUM(
            CASE
                WHEN CAST(strftime('%H', apply_timestamp) AS INTEGER) BETWEEN 0 AND 4
                THEN 1
                ELSE 0
            END
        ) AS f10_late_night_app_count,
        -- Post-decision application outcome features (f11-f12)
        SUM(CASE WHEN loan_status = 'Declined' THEN 1 ELSE 0 END) AS f11_declined_apps_count,
        ROUND(AVG(CASE WHEN loan_status = 'Declined' THEN 1.0 ELSE 0.0 END), 4) AS f12_rejection_rate,
        -- Application-level observed fraud label
        MAX(COALESCE(app_fraud_flag, 0)) AS app_fraud_flag
    FROM app_enriched
    GROUP BY customer_id
),
customer_trx_features AS (
    SELECT
        customer_id,
        -- Ongoing account behavior features (f13-f17)
        COUNT(transaction_id) AS f13_total_trx_count,
        ROUND(
            CAST(MAX(transaction_amount) AS REAL) / NULLIF(AVG(transaction_amount), 0),
            4
        ) AS f14_trx_amount_spike_ratio,
        SUM(CASE WHEN transaction_status = 'Failed' THEN 1 ELSE 0 END) AS f15_failed_trx_count,
        SUM(CASE WHEN account_balance_after_transaction <= 0 THEN 1 ELSE 0 END) AS f16_zero_balance_drain_count,
        SUM(COALESCE(is_international_transaction, 0)) AS f17_intl_trx_count,
        -- Transaction-level observed fraud label
        MAX(COALESCE(trx_fraud_flag, 0)) AS trx_fraud_flag
    FROM transactions
    GROUP BY customer_id
)
SELECT
    u.customer_id,
    -- Pre-decision feature block (10 features)
    u.f1_total_loan_apps,
    u.f2_max_loan_requested,
    u.f3_avg_monthly_income,
    u.f4_min_credit_score,
    u.f5_max_dti_ratio,
    COALESCE(u.f6_loan_to_income_ratio, 0.0) AS f6_loan_to_income_ratio,
    u.f7_max_device_shared_customers,
    u.f8_max_ip_shared_customers,
    u.f9_rapid_repeat_apps_24h,
    u.f10_late_night_app_count,
    -- Post-decision / ongoing monitoring feature block (7 features)
    u.f11_declined_apps_count,
    u.f12_rejection_rate,
    COALESCE(t.f13_total_trx_count, 0) AS f13_total_trx_count,
    COALESCE(t.f14_trx_amount_spike_ratio, 0.0) AS f14_trx_amount_spike_ratio,
    COALESCE(t.f15_failed_trx_count, 0) AS f15_failed_trx_count,
    COALESCE(t.f16_zero_balance_drain_count, 0) AS f16_zero_balance_drain_count,
    COALESCE(t.f17_intl_trx_count, 0) AS f17_intl_trx_count,
    -- Observed fraud flags and target label
    u.app_fraud_flag,
    COALESCE(t.trx_fraud_flag, 0) AS trx_fraud_flag,
    CASE
        WHEN u.app_fraud_flag = 1 OR COALESCE(t.trx_fraud_flag, 0) = 1 THEN 1
        ELSE 0
    END AS target_fraud_label
FROM customer_app_features u
LEFT JOIN customer_trx_features t
    ON u.customer_id = t.customer_id
ORDER BY u.customer_id ASC;
