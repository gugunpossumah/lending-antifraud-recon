"""End-to-end lending reconciliation, COA mapping, and fraud modeling pipeline (v2.0).

Loads raw CSVs from ``--raw-dir`` into SQLite (``--db-path``), executes the three
SQL scripts in ``sql/`` directly from disk as the single source of truth, runs
5-fold Stratified OOF RandomForest evaluation comparing Pre-Decision vs. Ongoing
Monitoring feature sets, and exports all processed outputs to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = REPO_ROOT / "sql"

RANDOM_STATE = 42
N_SPLITS = 5
DECISION_THRESHOLD = 0.50

RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

PRE_DECISION_FEATURES = [
    "f1_total_loan_apps",
    "f2_max_loan_requested",
    "f3_avg_monthly_income",
    "f4_min_credit_score",
    "f5_max_dti_ratio",
    "f6_loan_to_income_ratio",
    "f7_max_device_shared_customers",
    "f8_max_ip_shared_customers",
    "f9_rapid_repeat_apps_24h",
    "f10_late_night_app_count",
]

ONGOING_BEHAVIOR_FEATURES = [
    "f11_declined_apps_count",
    "f12_rejection_rate",
    "f13_total_trx_count",
    "f14_trx_amount_spike_ratio",
    "f15_failed_trx_count",
    "f16_zero_balance_drain_count",
    "f17_intl_trx_count",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v2.0 lending reconciliation and anti-fraud analytics pipeline."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Directory containing loan_applications.csv and transactions.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Output directory for processed CSV/JSON artifacts",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=REPO_ROOT / "data" / "lending_antifraud_recon.db",
        help="Path to the SQLite database file",
    )
    return parser.parse_args()


def load_and_stage_sqlite(raw_dir: Path, db_path: Path) -> tuple[sqlite3.Connection, dict[str, Any]]:
    apps_path = raw_dir / "loan_applications.csv"
    trx_path = raw_dir / "transactions.csv"
    if not apps_path.exists() or not trx_path.exists():
        raise FileNotFoundError(
            f"Missing raw input files in {raw_dir}. Expected loan_applications.csv and transactions.csv."
        )

    apps_df = pd.read_csv(apps_path, dtype={"application_id": "string", "customer_id": "string"})
    trx_df = pd.read_csv(
        trx_path,
        dtype={
            "transaction_id": "string",
            "application_id": "string",
            "customer_id": "string",
            "device_used": "string",
            "ip_address": "string",
        },
    )

    raw_apps_count = len(apps_df)
    raw_trx_count = len(trx_df)
    apps_df = apps_df.drop_duplicates(subset=["application_id"], keep="first").reset_index(drop=True)
    trx_df = trx_df.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    apps_dups_dropped = raw_apps_count - len(apps_df)
    trx_dups_dropped = raw_trx_count - len(trx_df)

    has_raw_cust_label = ("is_fraud_customer" in apps_df.columns) or ("is_fraud_customer" in trx_df.columns)
    raw_cust_label_map: pd.Series | None = None
    if "is_fraud_customer" in apps_df.columns:
        raw_cust_label_map = apps_df.groupby("customer_id")["is_fraud_customer"].max()
    elif "is_fraud_customer" in trx_df.columns:
        raw_cust_label_map = trx_df.groupby("customer_id")["is_fraud_customer"].max()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    apps_df.to_sql("loan_applications", conn, if_exists="replace", index=False)
    trx_df.to_sql("transactions", conn, if_exists="replace", index=False)

    index_statements = [
        "CREATE INDEX IF NOT EXISTS idx_apps_app_id ON loan_applications(application_id)",
        "CREATE INDEX IF NOT EXISTS idx_apps_cust_id ON loan_applications(customer_id)",
        "CREATE INDEX IF NOT EXISTS idx_apps_status ON loan_applications(loan_status)",
        "CREATE INDEX IF NOT EXISTS idx_apps_device_id ON loan_applications(device_id)",
        "CREATE INDEX IF NOT EXISTS idx_apps_ip ON loan_applications(ip_address)",
        "CREATE INDEX IF NOT EXISTS idx_trx_trx_id ON transactions(transaction_id)",
        "CREATE INDEX IF NOT EXISTS idx_trx_app_id ON transactions(application_id)",
        "CREATE INDEX IF NOT EXISTS idx_trx_cust_id ON transactions(customer_id)",
        "CREATE INDEX IF NOT EXISTS idx_trx_type_status ON transactions(transaction_type, transaction_status)",
    ]
    for stmt in index_statements:
        conn.execute(stmt)
    conn.commit()

    meta = {
        "n_applications": int(len(apps_df)),
        "n_transactions": int(len(trx_df)),
        "apps_dups_dropped": int(apps_dups_dropped),
        "trx_dups_dropped": int(trx_dups_dropped),
        "has_raw_cust_label": bool(has_raw_cust_label),
        "raw_cust_label_map": raw_cust_label_map,
        "has_intl_col": "is_international_transaction" in trx_df.columns,
    }
    return conn, meta


def execute_sql_file(conn: sqlite3.Connection, sql_path: Path) -> pd.DataFrame:
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL script not found: {sql_path}")
    query = sql_path.read_text(encoding="utf-8")
    return pd.read_sql_query(query, conn)


def compute_topk_metrics(y_true: np.ndarray, scores: np.ndarray, customer_ids: np.ndarray, frac: float) -> tuple[float, float, float]:
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    # Deterministic tie-breaking by customer_id ascending
    order = np.lexsort((customer_ids, -scores))
    top_idx = order[:k]
    tp_top = int(y_true[top_idx].sum())
    total_pos = int(y_true.sum())
    base_rate = float(total_pos / n) if n > 0 else 0.0
    precision_k = float(tp_top / k)
    recall_k = float(tp_top / total_pos) if total_pos > 0 else 0.0
    lift_k = float(precision_k / base_rate) if base_rate > 0 else 0.0
    return recall_k, precision_k, lift_k


def evaluate_oof_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_variant: str,
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["target_fraud_label"].to_numpy(dtype=int)
    customer_ids = df["customer_id"].to_numpy(dtype=str)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_proba = np.zeros(len(df), dtype=float)
    fold_importances = np.zeros((N_SPLITS, len(feature_cols)), dtype=float)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(**RF_PARAMS)),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        oof_proba[val_idx] = pipe.predict_proba(X[val_idx])[:, 1]
        fold_importances[fold_idx] = pipe.named_steps["clf"].feature_importances_

    mean_importances = fold_importances.mean(axis=0)
    imp_df = (
        pd.DataFrame(
            {
                "model_variant": model_variant,
                "feature": feature_cols,
                "importance": mean_importances,
            }
        )
        .sort_values("importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    imp_df["importance_pct"] = np.round(imp_df["importance"] * 100.0, 4)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)

    top_4_share = float(imp_df["importance"].head(4).sum())

    y_pred = (oof_proba >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    rec_5, prec_5, lift_5 = compute_topk_metrics(y, oof_proba, customer_ids, 0.05)
    rec_10, prec_10, _ = compute_topk_metrics(y, oof_proba, customer_ids, 0.10)

    metrics: dict[str, Any] = {
        "features": list(feature_cols),
        "n_features": int(len(feature_cols)),
        "roc_auc": round(float(roc_auc_score(y, oof_proba)), 6),
        "pr_auc": round(float(average_precision_score(y, oof_proba)), 6),
        "f1_at_05": round(float(f1_score(y, y_pred, zero_division=0)), 6),
        "precision_at_05": round(float(precision_score(y, y_pred, zero_division=0)), 6),
        "recall_at_05": round(float(recall_score(y, y_pred, zero_division=0)), 6),
        "recall_at_top_5pct": round(rec_5, 6),
        "precision_at_top_5pct": round(prec_5, 6),
        "lift_at_top_5pct": round(lift_5, 4),
        "recall_at_top_10pct": round(rec_10, 6),
        "precision_at_top_10pct": round(prec_10, 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "top_4_feature_importance_share": round(top_4_share, 6),
    }
    return oof_proba, metrics, imp_df


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    db_path = args.db_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Lending Anti-Fraud & Reconciliation Pipeline (v2.0) ===")
    print(f"Raw directory:    {raw_dir}")
    print(f"SQLite database:  {db_path}")
    print(f"Output directory: {out_dir}")

    conn, meta = load_and_stage_sqlite(raw_dir, db_path)
    try:
        print(
            f"\n[1/4] Loaded raw CSVs -> SQLite "
            f"(applications={meta['n_applications']:,}, dups_dropped={meta['apps_dups_dropped']}; "
            f"transactions={meta['n_transactions']:,}, dups_dropped={meta['trx_dups_dropped']})"
        )

        # Execute SQL files directly from disk as single source of truth
        recon_sql = SQL_DIR / "01_reconciliation.sql"
        feat_sql = SQL_DIR / "02_fraud_features.sql"
        coa_sql = SQL_DIR / "03_coa_mapping.sql"

        print(f"[2/4] Executing SQL scripts from {SQL_DIR} ...")
        recon_df = execute_sql_file(conn, recon_sql)
        feat_df = execute_sql_file(conn, feat_sql)
        coa_df = execute_sql_file(conn, coa_sql)
    finally:
        conn.close()

    # Check raw is_fraud_customer relationship transparently (never used as feature)
    if meta["has_raw_cust_label"] and meta["raw_cust_label_map"] is not None:
        raw_aligned = feat_df["customer_id"].map(meta["raw_cust_label_map"]).fillna(0).astype(int)
        mismatches = int((raw_aligned != feat_df["target_fraud_label"]).sum())
        print(
            f"Label check: raw is_fraud_customer found (excluded from features); "
            f"mismatches vs target_fraud_label = {mismatches:,}"
        )
    else:
        print(
            "Label check: is_fraud_customer is NOT present in raw CSVs; "
            "target_fraud_label is derived strictly as (app_fraud_flag=1 OR trx_fraud_flag=1)."
        )

    # Confirm feature sets
    missing_pre = [c for c in PRE_DECISION_FEATURES if c not in feat_df.columns]
    if missing_pre:
        raise ValueError(f"Missing expected pre-decision features from SQL output: {missing_pre}")
    ongoing_extra = [c for c in ONGOING_BEHAVIOR_FEATURES if c in feat_df.columns]
    if not meta["has_intl_col"] and "f17_intl_trx_count" in ongoing_extra:
        ongoing_extra.remove("f17_intl_trx_count")
    ongoing_features = PRE_DECISION_FEATURES + ongoing_extra

    # 5-fold Stratified OOF modeling
    print(f"[3/4] Running {N_SPLITS}-fold Stratified OOF CV (seed={RANDOM_STATE}) ...")
    print(f"      Note: f7/f8 network counts are computed globally over loan_applications.")
    pre_oof, pre_metrics, pre_imp_df = evaluate_oof_model(feat_df, PRE_DECISION_FEATURES, "pre_decision")
    ong_oof, ong_metrics, ong_imp_df = evaluate_oof_model(feat_df, ongoing_features, "ongoing_monitoring")

    feat_df["pre_decision_risk_score"] = np.round(pre_oof * 100.0, 2)
    feat_df["ongoing_risk_score"] = np.round(ong_oof * 100.0, 2)
    feat_df = feat_df.sort_values(
        ["ongoing_risk_score", "pre_decision_risk_score", "customer_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    imp_all_df = pd.concat([pre_imp_df, ong_imp_df], ignore_index=True)

    n_customers = int(len(feat_df))
    n_fraud_cust = int(feat_df["target_fraud_label"].sum())
    fraud_rate_pct = round(100.0 * n_fraud_cust / n_customers, 4)

    metrics_payload: dict[str, Any] = {
        "cv_config": {
            "n_splits": N_SPLITS,
            "random_state": RANDOM_STATE,
            "decision_threshold": DECISION_THRESHOLD,
            "model_type": "Pipeline(SimpleImputer(median) + RandomForestClassifier)",
            "rf_params": RF_PARAMS,
        },
        "dataset_summary": {
            "n_customers": n_customers,
            "n_applications": meta["n_applications"],
            "n_transactions": meta["n_transactions"],
            "n_observed_fraud_customers": n_fraud_cust,
            "observed_fraud_rate_pct": fraud_rate_pct,
        },
        "pre_decision_model": pre_metrics,
        "ongoing_monitoring_model": ong_metrics,
    }

    # Export artifacts
    recon_out = out_dir / "summary_reconciliation.csv"
    coa_out = out_dir / "summary_coa_mapping.csv"
    scores_out = out_dir / "summary_customer_fraud_scores.csv"
    imp_out = out_dir / "summary_feature_importance.csv"
    metrics_out = out_dir / "model_metrics.json"

    recon_df.to_csv(recon_out, index=False)
    coa_df.to_csv(coa_out, index=False)
    feat_df.to_csv(scores_out, index=False)
    imp_all_df.to_csv(imp_out, index=False)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Summary logging
    print(f"[4/4] Exported 5 artifacts to {out_dir}:")
    for p in (recon_out, coa_out, scores_out, imp_out, metrics_out):
        print(f"      - {p.name}")

    # Reconciliation tie-out summary
    coa_disb_succ = float(
        coa_df.loc[
            (coa_df["transaction_type"] == "Loan Disbursement") & (coa_df["transaction_status"] == "Success"),
            "total_debit",
        ].sum()
    )
    coa_disb_fail = float(
        coa_df.loc[
            (coa_df["transaction_type"] == "Loan Disbursement") & (coa_df["transaction_status"] == "Failed"),
            "total_nominal_amount",
        ].sum()
    )
    recon_settled = float(recon_df["settled_disb_amount"].sum())
    recon_failed = float(recon_df["failed_disb_amount"].sum())
    coa_total_dr = float(coa_df["total_debit"].sum())
    coa_total_cr = float(coa_df["total_credit"].sum())

    print("\n--- Reconciliation & GL Tie-Out ---")
    print(f"Recon rows:                {len(recon_df):,} (unique recon_id: {recon_df['recon_id'].nunique():,})")
    print(f"Settled Disb (Recon/COA):  ${recon_settled:,.2f} / ${coa_disb_succ:,.2f} (diff: ${recon_settled - coa_disb_succ:,.6f})")
    print(f"Failed Disb (Recon/COA):   ${recon_failed:,.2f} / ${coa_disb_fail:,.2f} (diff: ${recon_failed - coa_disb_fail:,.6f})")
    print(f"COA Mapped GL (Dr / Cr):   ${coa_total_dr:,.2f} / ${coa_total_cr:,.2f} (diff: ${coa_total_dr - coa_total_cr:,.6f})")

    status_summary = (
        recon_df.groupby("reconciliation_status", as_index=False)
        .agg(
            count=("recon_id", "count"),
            approved_amount=("approved_amount", "sum"),
            settled_disb_amount=("settled_disb_amount", "sum"),
            failed_disb_amount=("failed_disb_amount", "sum"),
            unreconciled_variance=("unreconciled_variance", "sum"),
        )
        .sort_values("count", ascending=False)
    )
    print("\n--- Reconciliation Status Breakdown ---")
    print(status_summary.to_string(index=False))

    print("\n--- Model Performance Summary (5-Fold OOF) ---")
    print(
        f"Pre-Decision ({pre_metrics['n_features']} features):       "
        f"ROC-AUC={pre_metrics['roc_auc']:.4f} | PR-AUC={pre_metrics['pr_auc']:.4f} | "
        f"Recall@5%={pre_metrics['recall_at_top_5pct']*100:.2f}% | Lift@5%={pre_metrics['lift_at_top_5pct']:.2f}x | "
        f"Top4Share={pre_metrics['top_4_feature_importance_share']*100:.2f}%"
    )
    print(
        f"Ongoing Monitoring ({ong_metrics['n_features']} features): "
        f"ROC-AUC={ong_metrics['roc_auc']:.4f} | PR-AUC={ong_metrics['pr_auc']:.4f} | "
        f"Recall@5%={ong_metrics['recall_at_top_5pct']*100:.2f}% | Lift@5%={ong_metrics['lift_at_top_5pct']:.2f}x | "
        f"Top4Share={ong_metrics['top_4_feature_importance_share']*100:.2f}%"
    )
    print("\n=== Pipeline Completed Successfully ===")


if __name__ == "__main__":
    main()
