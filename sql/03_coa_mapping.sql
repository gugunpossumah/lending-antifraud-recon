-- ============================================================================
-- 03_coa_mapping.sql
-- Automated Chart of Accounts (COA) Double-Entry Mapping & Fraud Exposure
-- Enforces:
--   1. Only settled ('Success') transactions post to the General Ledger (GL).
--   2. 'Failed' / non-settled transactions are excluded (debit = 0, credit = 0).
--   3. Unknown / 'Fee Adjustment' types are quarantined for Accounting Review
--      with zero GL debit/credit postings.
--   4. Final aggregated totals are rounded to 2 decimal places
--      (ROUND(SUM(...), 2)) while preserving exact $0.00 tie-out to
--      01_reconciliation.sql.
-- ============================================================================

WITH classified_transactions AS (
    SELECT
        transaction_id,
        transaction_type,
        transaction_status,
        transaction_amount,
        COALESCE(trx_fraud_flag, 0) AS trx_fraud_flag,
        CASE
            WHEN transaction_status != 'Success' THEN 'Excluded from GL'
            WHEN transaction_type IN (
                'Loan Disbursement',
                'EMI Payment',
                'Deposit',
                'Bill Payment',
                'Card Payment',
                'Fund Transfer'
            ) THEN 'Posted to GL'
            ELSE 'Pending GL Mapping (Unmapped)'
        END AS gl_posting_status,
        CASE
            WHEN transaction_status != 'Success' THEN 'EXCLUDED'
            WHEN transaction_type = 'Loan Disbursement' THEN '1-1300 Loan Receivable'
            WHEN transaction_type = 'EMI Payment' THEN '1-1100 Cash & Bank'
            WHEN transaction_type = 'Deposit' THEN '1-1100 Cash & Bank'
            WHEN transaction_type IN ('Bill Payment', 'Card Payment', 'Fund Transfer')
                THEN '2-1100 Customer Deposits'
            ELSE 'UNMAPPED'
        END AS debit_account,
        CASE
            WHEN transaction_status != 'Success' THEN 'EXCLUDED'
            WHEN transaction_type = 'Loan Disbursement' THEN '1-1100 Cash & Bank'
            WHEN transaction_type = 'EMI Payment' THEN '1-1300 Loan Receivable'
            WHEN transaction_type = 'Deposit' THEN '2-1100 Customer Deposits'
            WHEN transaction_type IN ('Bill Payment', 'Card Payment', 'Fund Transfer')
                THEN '1-1100 Cash & Bank'
            ELSE 'UNMAPPED'
        END AS credit_account,
        CASE
            WHEN transaction_status != 'Success'
                THEN 'No GL Posting (Failed / Non-Settled Transaction)'
            WHEN transaction_type = 'Loan Disbursement'
                THEN 'Dr 1-1300 Loan Receivable / Cr 1-1100 Cash & Bank'
            WHEN transaction_type = 'EMI Payment'
                THEN 'Dr 1-1100 Cash & Bank / Cr 1-1300 Loan Receivable'
            WHEN transaction_type = 'Deposit'
                THEN 'Dr 1-1100 Cash & Bank / Cr 2-1100 Customer Deposits'
            WHEN transaction_type IN ('Bill Payment', 'Card Payment', 'Fund Transfer')
                THEN 'Dr 2-1100 Customer Deposits / Cr 1-1100 Cash & Bank'
            ELSE 'Unmapped Account (Accounting Review Required)'
        END AS coa_journal_mapping,
        CASE
            WHEN transaction_status = 'Success'
             AND transaction_type IN (
                 'Loan Disbursement',
                 'EMI Payment',
                 'Deposit',
                 'Bill Payment',
                 'Card Payment',
                 'Fund Transfer'
             )
            THEN 1
            ELSE 0
        END AS is_posted_mapped
    FROM transactions
)
SELECT
    transaction_type,
    transaction_status,
    gl_posting_status,
    debit_account,
    credit_account,
    coa_journal_mapping,
    COUNT(transaction_id) AS total_transactions,
    ROUND(SUM(transaction_amount), 2) AS total_nominal_amount,
    ROUND(SUM(CASE WHEN is_posted_mapped = 1 THEN transaction_amount ELSE 0.0 END), 2) AS total_debit,
    ROUND(SUM(CASE WHEN is_posted_mapped = 1 THEN transaction_amount ELSE 0.0 END), 2) AS total_credit,
    SUM(CASE WHEN trx_fraud_flag = 1 THEN 1 ELSE 0 END) AS flagged_fraud_count,
    ROUND(SUM(CASE WHEN trx_fraud_flag = 1 THEN transaction_amount ELSE 0.0 END), 2) AS flagged_fraud_amount
FROM classified_transactions
GROUP BY
    transaction_type,
    transaction_status,
    gl_posting_status,
    debit_account,
    credit_account,
    coa_journal_mapping
ORDER BY
    CASE gl_posting_status
        WHEN 'Posted to GL' THEN 1
        WHEN 'Pending GL Mapping (Unmapped)' THEN 2
        ELSE 3
    END ASC,
    total_nominal_amount DESC,
    transaction_type ASC;
