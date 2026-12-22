-- ============================================================================
-- 01_reconciliation.sql
-- Application-Level Two-Way Lending & Disbursement Reconciliation
-- Grain: One row per Approved application_id, plus one row per orphan or
--        unauthorized Loan Disbursement (COALESCE(app_id, 'ORPHAN_' || trx_id)).
-- Compatibility: SQLite 3.35+ (LEFT JOIN + UNION ALL emulating FULL OUTER JOIN)
-- Note: Intermediate sums remain unrounded to prevent rounding drift vs GL/COA.
-- ============================================================================

WITH approved_loans AS (
    SELECT
        application_id,
        customer_id,
        loan_amount_requested AS approved_amount
    FROM loan_applications
    WHERE loan_status = 'Approved'
),
disbursement_by_app AS (
    SELECT
        application_id,
        COUNT(transaction_id) AS total_disb_trx,
        SUM(CASE WHEN transaction_status = 'Success' THEN 1 ELSE 0 END) AS success_disb_count,
        SUM(CASE WHEN transaction_status = 'Failed' THEN 1 ELSE 0 END) AS failed_disb_count,
        SUM(CASE WHEN transaction_status = 'Success' THEN transaction_amount ELSE 0.0 END) AS settled_disb_amount,
        SUM(CASE WHEN transaction_status = 'Failed' THEN transaction_amount ELSE 0.0 END) AS failed_disb_amount
    FROM transactions
    WHERE transaction_type = 'Loan Disbursement'
      AND application_id IS NOT NULL
    GROUP BY application_id
),
orphan_disbursements AS (
    SELECT
        COALESCE(t.application_id, 'ORPHAN_' || t.transaction_id) AS recon_id,
        t.application_id,
        MAX(t.customer_id) AS customer_id,
        COUNT(t.transaction_id) AS total_disb_trx,
        SUM(CASE WHEN t.transaction_status = 'Success' THEN 1 ELSE 0 END) AS success_disb_count,
        SUM(CASE WHEN t.transaction_status = 'Failed' THEN 1 ELSE 0 END) AS failed_disb_count,
        SUM(CASE WHEN t.transaction_status = 'Success' THEN t.transaction_amount ELSE 0.0 END) AS settled_disb_amount,
        SUM(CASE WHEN t.transaction_status = 'Failed' THEN t.transaction_amount ELSE 0.0 END) AS failed_disb_amount
    FROM transactions t
    LEFT JOIN approved_loans a
        ON t.application_id = a.application_id
    WHERE t.transaction_type = 'Loan Disbursement'
      AND a.application_id IS NULL
    GROUP BY COALESCE(t.application_id, 'ORPHAN_' || t.transaction_id), t.application_id
),
combined_recon AS (
    -- Direction 1: Every Approved loan application matched to its disbursement transactions
    SELECT
        a.application_id AS recon_id,
        a.application_id,
        a.customer_id,
        1 AS is_approved_app,
        a.approved_amount,
        COALESCE(d.total_disb_trx, 0) AS total_disb_trx,
        COALESCE(d.success_disb_count, 0) AS success_disb_count,
        COALESCE(d.failed_disb_count, 0) AS failed_disb_count,
        COALESCE(d.settled_disb_amount, 0.0) AS settled_disb_amount,
        COALESCE(d.failed_disb_amount, 0.0) AS failed_disb_amount
    FROM approved_loans a
    LEFT JOIN disbursement_by_app d
        ON a.application_id = d.application_id

    UNION ALL

    -- Direction 2: Unauthorized / orphan disbursements with no matching Approved application
    SELECT
        o.recon_id,
        o.application_id,
        o.customer_id,
        0 AS is_approved_app,
        0.0 AS approved_amount,
        o.total_disb_trx,
        o.success_disb_count,
        o.failed_disb_count,
        o.settled_disb_amount,
        o.failed_disb_amount
    FROM orphan_disbursements o
)
SELECT
    recon_id,
    application_id,
    customer_id,
    approved_amount,
    total_disb_trx,
    success_disb_count,
    failed_disb_count,
    settled_disb_amount,
    failed_disb_amount,
    ROUND(approved_amount - settled_disb_amount, 2) AS unreconciled_variance,
    CASE
        WHEN is_approved_app = 0 AND settled_disb_amount > 0
            THEN 'Unauthorized Disbursement (No Approval)'
        WHEN is_approved_app = 0 AND settled_disb_amount = 0
            THEN 'Orphan Failed Disbursement (No Approval)'
        WHEN total_disb_trx = 0
            THEN 'Unrecorded / Pending Disbursement'
        WHEN ABS(approved_amount - settled_disb_amount) <= 0.01 AND failed_disb_count > 0
            THEN 'Reconciled (With Prior Failed Retry)'
        WHEN ABS(approved_amount - settled_disb_amount) <= 0.01
            THEN 'Reconciled'
        WHEN settled_disb_amount = 0 AND failed_disb_amount > 0
            THEN 'Disbursement Failed (Re-trigger Required)'
        WHEN settled_disb_amount > approved_amount + 0.01
            THEN 'Over-Disbursement'
        ELSE 'Under-Disbursement'
    END AS reconciliation_status
FROM combined_recon
ORDER BY ABS(approved_amount - settled_disb_amount) DESC, recon_id ASC;
