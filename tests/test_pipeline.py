"""Automated data quality, accounting tie-out, and anti-leakage tests for Milestone 2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

ORPHAN_STATUSES = {
    "Unauthorized Disbursement (No Approval)",
    "Orphan Failed Disbursement (No Approval)",
}


@pytest.fixture(scope="module")
def recon_df() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "summary_reconciliation.csv")


@pytest.fixture(scope="module")
def coa_df() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "summary_coa_mapping.csv")


@pytest.fixture(scope="module")
def scores_df() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "summary_customer_fraud_scores.csv")


@pytest.fixture(scope="module")
def model_metrics() -> dict:
    return json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))


def test_primary_keys_unique(recon_df: pd.DataFrame, scores_df: pd.DataFrame) -> None:
    assert recon_df["recon_id"].notna().all(), "recon_id contains null values"
    assert recon_df["recon_id"].duplicated().sum() == 0, "Duplicate recon_id detected"
    assert scores_df["customer_id"].notna().all(), "customer_id contains null values"
    assert scores_df["customer_id"].duplicated().sum() == 0, "Duplicate customer_id detected"


def test_recon_to_coa_exact_tieout(recon_df: pd.DataFrame, coa_df: pd.DataFrame) -> None:
    disb_success = coa_df[
        (coa_df["transaction_type"] == "Loan Disbursement")
        & (coa_df["transaction_status"] == "Success")
    ]
    disb_failed = coa_df[
        (coa_df["transaction_type"] == "Loan Disbursement")
        & (coa_df["transaction_status"] == "Failed")
    ]
    assert len(disb_success) == 1, "Expected exactly one Loan Disbursement (Success) COA row"
    assert len(disb_failed) == 1, "Expected exactly one Loan Disbursement (Failed) COA row"

    recon_settled = float(recon_df["settled_disb_amount"].sum())
    coa_settled_debit = float(disb_success["total_debit"].sum())
    coa_settled_nominal = float(disb_success["total_nominal_amount"].sum())
    assert abs(recon_settled - coa_settled_debit) <= 0.01, (
        f"Settled disbursement tie-out failed vs COA debit: {recon_settled} vs {coa_settled_debit}"
    )
    assert abs(recon_settled - coa_settled_nominal) <= 0.01, (
        f"Settled disbursement tie-out failed vs COA nominal: {recon_settled} vs {coa_settled_nominal}"
    )

    recon_failed = float(recon_df["failed_disb_amount"].sum())
    coa_failed_nominal = float(disb_failed["total_nominal_amount"].sum())
    assert abs(recon_failed - coa_failed_nominal) <= 0.01, (
        f"Failed disbursement tie-out failed vs COA nominal: {recon_failed} vs {coa_failed_nominal}"
    )


def test_failed_transactions_excluded_from_gl(coa_df: pd.DataFrame) -> None:
    failed_rows = coa_df[coa_df["transaction_status"] == "Failed"]
    assert len(failed_rows) > 0, "Expected Failed transaction rows in COA summary"
    assert (failed_rows["gl_posting_status"] == "Excluded from GL").all(), (
        "One or more Failed transaction types were posted to GL"
    )
    assert (failed_rows["total_debit"] == 0.0).all(), "Failed rows must have zero total_debit"
    assert (failed_rows["total_credit"] == 0.0).all(), "Failed rows must have zero total_credit"


def test_coa_double_entry_balance(coa_df: pd.DataFrame) -> None:
    posted_mapped = coa_df[coa_df["gl_posting_status"] == "Posted to GL"]
    assert len(posted_mapped) > 0, "Expected mapped GL rows"
    assert (posted_mapped["debit_account"] != "UNMAPPED").all(), (
        "Unmapped rows must not have gl_posting_status == 'Posted to GL'"
    )
    total_debit = float(posted_mapped["total_debit"].sum())
    total_credit = float(posted_mapped["total_credit"].sum())
    total_nominal = float(posted_mapped["total_nominal_amount"].sum())
    assert math.isclose(total_debit, total_credit, abs_tol=1e-6), (
        f"GL double-entry imbalance: debit={total_debit}, credit={total_credit}"
    )
    assert abs(total_nominal - total_debit) <= 0.01, (
        f"Posted to GL nominal ({total_nominal}) does not equal total_debit ({total_debit})"
    )

    fee_success = coa_df[
        (coa_df["transaction_type"] == "Fee Adjustment")
        & (coa_df["transaction_status"] == "Success")
    ]
    assert len(fee_success) == 1, "Expected Fee Adjustment (Success) row for exception audit"
    assert fee_success["gl_posting_status"].iloc[0] == "Pending GL Mapping (Unmapped)"
    assert fee_success["debit_account"].iloc[0] == "UNMAPPED"
    assert fee_success["credit_account"].iloc[0] == "UNMAPPED"
    assert "Unmapped Account" in fee_success["coa_journal_mapping"].iloc[0]
    assert float(fee_success["total_debit"].iloc[0]) == 0.0
    assert float(fee_success["total_credit"].iloc[0]) == 0.0


def test_reconciliation_health_sanity(recon_df: pd.DataFrame) -> None:
    approved_df = recon_df[~recon_df["reconciliation_status"].isin(ORPHAN_STATUSES)]
    assert len(approved_df) > 0, "Expected approved loan rows in reconciliation output"

    reconciled_mask = approved_df["reconciliation_status"].isin(
        {"Reconciled", "Reconciled (With Prior Failed Retry)"}
    )
    reconciled_rate = float(reconciled_mask.mean())
    assert 0.90 < reconciled_rate < 0.99, (
        f"Reconciled rate among Approved loans ({reconciled_rate:.4f}) outside (0.90, 0.99)"
    )

    unauth_count = int(
        (recon_df["reconciliation_status"] == "Unauthorized Disbursement (No Approval)").sum()
    )
    assert unauth_count > 0, "Expected Unauthorized Disbursement (No Approval) rows to be detected"


def test_fraud_scores_valid_and_no_nans(scores_df: pd.DataFrame) -> None:
    for col in ("pre_decision_risk_score", "ongoing_risk_score"):
        assert col in scores_df.columns, f"Missing score column: {col}"
        assert scores_df[col].isna().sum() == 0, f"{col} contains NaN values"
        assert (scores_df[col] >= 0.0).all() and (scores_df[col] <= 100.0).all(), (
            f"{col} contains values outside [0, 100]"
        )


def test_anti_leakage_model_bounds(model_metrics: dict) -> None:
    pre_auc = float(model_metrics["pre_decision_model"]["roc_auc"])
    ongoing_auc = float(model_metrics["ongoing_monitoring_model"]["roc_auc"])
    assert 0.65 <= pre_auc <= 0.95, f"pre_decision_model roc_auc ({pre_auc}) outside [0.65, 0.95]"
    assert ongoing_auc < 0.99, f"ongoing_monitoring_model roc_auc ({ongoing_auc}) >= 0.99 (leakage risk)"
