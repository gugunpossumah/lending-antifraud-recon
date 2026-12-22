"""Interactive Lending Reconciliation, Anti-Fraud & COA Audit Dashboard (v2.0).

Reads all metrics, scores, reconciliation records, and GL mappings dynamically
from ``data/processed/`` with zero hardcoded figures.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Lending Anti-Fraud & Reconciliation",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# DESIGN TOKENS & CONSTANTS
# ============================================================================
PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"

COLOR_TEAL = "#0F766E"
COLOR_STEEL = "#0E7490"
COLOR_AMBER = "#B45309"
COLOR_AMBER_BRIGHT = "#D97706"
COLOR_CRIMSON = "#B91C1C"
COLOR_SLATE = "#475569"
COLOR_GRID = "rgba(15, 23, 42, 0.08)"

TIER_LOW = "Low Risk"
TIER_MED = "Medium Risk (Review)"
TIER_HIGH = "High Risk (Audit / Hold)"

UNAUTH_STATUS = "Unauthorized Disbursement (No Approval)"
ORPHAN_FAILED_STATUS = "Orphan Failed Disbursement (No Approval)"
RECONCILED_STATUSES = {
    "Reconciled",
    "Reconciled (With Prior Failed Retry)",
}
ORPHAN_STATUSES = {UNAUTH_STATUS, ORPHAN_FAILED_STATUS}

GL_POSTED = "Posted to GL"
GL_PENDING = "Pending GL Mapping (Unmapped)"
GL_EXCLUDED = "Excluded from GL"

FEATURE_LABELS = {
    "f1_total_loan_apps": "Total Loan Applications (f1)",
    "f2_max_loan_requested": "Max Loan Requested (f2)",
    "f3_avg_monthly_income": "Avg Monthly Income (f3)",
    "f4_min_credit_score": "Min Credit Score (f4)",
    "f5_max_dti_ratio": "Max Debt-to-Income Ratio (f5)",
    "f6_loan_to_income_ratio": "Loan-to-Income Ratio (f6)",
    "f7_max_device_shared_customers": "Shared Device Customers (f7)",
    "f8_max_ip_shared_customers": "Shared IP Customers (f8)",
    "f9_rapid_repeat_apps_24h": "Rapid Repeat Apps <=24h (f9)",
    "f10_late_night_app_count": "Late-Night Apps 00:00–04:59 (f10)",
    "f11_declined_apps_count": "Declined Applications (f11)",
    "f12_rejection_rate": "Application Rejection Rate (f12)",
    "f13_total_trx_count": "Total Transactions (f13)",
    "f14_trx_amount_spike_ratio": "Trx Amount Spike Ratio (f14)",
    "f15_failed_trx_count": "Failed Transactions (f15)",
    "f16_zero_balance_drain_count": "Zero-Balance Drains (f16)",
    "f17_intl_trx_count": "International Transactions (f17)",
}

# Restrained Operate-mode styling: tabular numerals, crisp hierarchy, zero clutter
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        font-weight: 600;
        letter-spacing: -0.02em;
    }
    [data-testid="stMetricDelta"] {
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 0.5rem;
        padding-bottom: 0.5rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# HELPERS & DATA LOADING
# ============================================================================
_SUPPORTS_DELTA_ARROW = "delta_arrow" in inspect.signature(st.metric).parameters


def metric_info(
    container: Any,
    label: str,
    value: str,
    delta: str | None = None,
    help: str | None = None,
) -> None:
    """Render an st.metric card without misleading trend arrows on static sub-labels."""
    kwargs: dict[str, Any] = {"delta_color": "off"}
    if help is not None:
        kwargs["help"] = help
    if _SUPPORTS_DELTA_ARROW and delta is not None:
        kwargs["delta_arrow"] = "off"
    container.metric(label, value, delta, **kwargs)


def format_usd_compact(value: float) -> str:
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.1f}K"
    return f"{sign}${abs_val:,.2f}"


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        title=dict(font=dict(size=14), x=0.0, xanchor="left"),
        margin=dict(l=8, r=16, t=52, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
        ),
    )
    fig.update_xaxes(gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID)
    fig.update_yaxes(gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID)
    return fig


@st.cache_data
def load_artifacts(
    processed_dir_str: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    base = Path(processed_dir_str)
    recon = pd.read_csv(base / "summary_reconciliation.csv")
    coa = pd.read_csv(base / "summary_coa_mapping.csv")
    scores = pd.read_csv(base / "summary_customer_fraud_scores.csv")
    importance = pd.read_csv(base / "summary_feature_importance.csv")
    metrics = json.loads((base / "model_metrics.json").read_text(encoding="utf-8"))
    return recon, coa, scores, importance, metrics


required_files = [
    "summary_reconciliation.csv",
    "summary_coa_mapping.csv",
    "summary_customer_fraud_scores.csv",
    "summary_feature_importance.csv",
    "model_metrics.json",
]
missing_files = [f for f in required_files if not (PROCESSED_DIR / f).exists()]
if missing_files:
    st.error(
        "Processed artifacts are missing from `data/processed/`: "
        + ", ".join(missing_files)
        + ". Run `python src/02_run_pipeline.py` to generate them before launching the app."
    )
    st.stop()

df_recon, df_coa, df_scores_raw, df_importance_all, metrics = load_artifacts(
    str(PROCESSED_DIR)
)

ds_summary = metrics["dataset_summary"]
cv_cfg = metrics["cv_config"]
pre_metrics = metrics["pre_decision_model"]
ong_metrics = metrics["ongoing_monitoring_model"]
decision_threshold = float(cv_cfg["decision_threshold"])
cv_seed = int(cv_cfg["random_state"])
cv_splits = int(cv_cfg["n_splits"])

# ============================================================================
# HEADER & DATA GOVERNANCE NOTICE
# ============================================================================
st.title("Lending Anti-Fraud & Financial Reconciliation")
st.caption(
    "Dual-stage fraud risk scoring, application-level two-way disbursement reconciliation, "
    "and double-entry General Ledger (COA) controls."
)

st.info(
    f"**Data Notice:** Powered by a deterministic (`seed={cv_seed}`) relational synthetic "
    f"fintech dataset ({ds_summary['n_customers']:,} customers | "
    f"{ds_summary['n_applications']:,} applications | "
    f"{ds_summary['n_transactions']:,} transactions) engineered to eliminate v1.0 "
    "public-dataset scale mismatches and target leakage."
)

# ============================================================================
# SIDEBAR: MODEL VARIANT, THRESHOLDS & OOF SUMMARY
# ============================================================================
st.sidebar.header("Control Panel")

pre_label = f"Pre-Decision Underwriting ({pre_metrics['n_features']} Features)"
ong_label = f"Ongoing Account Monitoring ({ong_metrics['n_features']} Features)"

selected_model_label = st.sidebar.radio(
    "Active Model Variant",
    options=[ong_label, pre_label],
    index=0,
    help=(
        "Pre-Decision uses only application and shared-network features available before "
        "underwriting. Ongoing Monitoring adds post-decision and account transaction signals."
    ),
)

if selected_model_label == pre_label:
    active_variant = "pre_decision"
    active_score_col = "pre_decision_risk_score"
    active_metrics = pre_metrics
    active_short_name = "Pre-Decision"
else:
    active_variant = "ongoing_monitoring"
    active_score_col = "ongoing_risk_score"
    active_metrics = ong_metrics
    active_short_name = "Ongoing Monitoring"

st.sidebar.divider()
st.sidebar.subheader("Risk Tier Thresholds")
st.sidebar.caption("Adjust score cutoffs to simulate alert volume, recall, and precision.")

high_risk_threshold = st.sidebar.slider(
    "High-Risk Cutoff (Audit / Hold)",
    min_value=30,
    max_value=95,
    value=60,
    step=5,
)
medium_risk_threshold = st.sidebar.slider(
    "Medium-Risk Cutoff (Manual Review)",
    min_value=5,
    max_value=high_risk_threshold - 5,
    value=min(35, high_risk_threshold - 5),
    step=5,
)

# Apply dynamic tiers for the active model variant
df_scores = df_scores_raw.copy()
df_scores["active_risk_score"] = df_scores[active_score_col].astype(float)
df_scores["dynamic_risk_tier"] = pd.cut(
    df_scores["active_risk_score"],
    bins=[-1.0, float(medium_risk_threshold), float(high_risk_threshold), 100.0],
    labels=[TIER_LOW, TIER_MED, TIER_HIGH],
)

df_imp_active = (
    df_importance_all[df_importance_all["model_variant"] == active_variant]
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

total_customers = int(len(df_scores))
total_actual_frauds = int(df_scores["target_fraud_label"].sum())
high_risk_df = df_scores[df_scores["dynamic_risk_tier"] == TIER_HIGH]
medium_risk_df = df_scores[df_scores["dynamic_risk_tier"] == TIER_MED]
captured_frauds_high = int(high_risk_df["target_fraud_label"].sum())
false_alarms_high = int(len(high_risk_df) - captured_frauds_high)
capture_rate_high = (
    captured_frauds_high / total_actual_frauds * 100.0 if total_actual_frauds > 0 else 0.0
)
precision_high = (
    captured_frauds_high / len(high_risk_df) * 100.0 if len(high_risk_df) > 0 else 0.0
)
queue_share_pct = len(high_risk_df) / total_customers * 100.0 if total_customers > 0 else 0.0

st.sidebar.divider()
st.sidebar.subheader(f"{cv_splits}-Fold OOF Model Summary")
st.sidebar.markdown(
    f"""
- **Variant:** {active_short_name} ({active_metrics['n_features']} features)
- **ROC-AUC:** `{active_metrics['roc_auc']:.4f}`
- **PR-AUC:** `{active_metrics['pr_auc']:.4f}`
- **Recall @ Top 5%:** `{active_metrics['recall_at_top_5pct'] * 100:.2f}%`
- **Lift @ Top 5%:** `{active_metrics['lift_at_top_5pct']:.2f}x`
- **F1 @ {decision_threshold:.2f}:** `{active_metrics['f1_at_05']:.4f}`
"""
)
st.sidebar.caption(
    f"At score > {high_risk_threshold}: **{len(high_risk_df):,}** customers "
    f"({queue_share_pct:.2f}%) enter the High-Risk queue — "
    f"recall **{capture_rate_high:.1f}%**, precision **{precision_high:.1f}%**, "
    f"false alarms **{false_alarms_high:,}**."
)

# ============================================================================
# TABS
# ============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Anti-Fraud Risk Scoring",
        "Two-Way Disbursement Reconciliation",
        "COA Journal Mapping & Fraud Exposure",
        "Customer & Application Audit Lookup",
    ]
)

# ============================================================================
# TAB 1: ANTI-FRAUD RISK SCORING
# ============================================================================
with tab1:
    st.subheader(f"Customer Risk Scoring — {active_short_name}")

    top4_share_pct = float(active_metrics["top_4_feature_importance_share"]) * 100.0
    driver_1_name = FEATURE_LABELS.get(
        str(df_imp_active.iloc[0]["feature"]), str(df_imp_active.iloc[0]["feature"])
    )
    driver_1_pct = float(df_imp_active.iloc[0]["importance"]) * 100.0
    driver_2_name = FEATURE_LABELS.get(
        str(df_imp_active.iloc[1]["feature"]), str(df_imp_active.iloc[1]["feature"])
    )
    driver_2_pct = float(df_imp_active.iloc[1]["importance"]) * 100.0

    st.info(
        f"**Model Overview:** Across **{total_customers:,}** customers "
        f"(observed fraud rate **{ds_summary['observed_fraud_rate_pct']:.2f}%** / "
        f"**{total_actual_frauds:,}** cases), the top 4 features account for "
        f"**{top4_share_pct:.1f}%** of model importance — led by {driver_1_name} "
        f"(**{driver_1_pct:.1f}%**) and {driver_2_name} (**{driver_2_pct:.1f}%**)."
    )

    k1, k2, k3, k4 = st.columns(4)
    metric_info(
        k1,
        "Total Customers",
        f"{total_customers:,}",
        f"Mean score: {df_scores['active_risk_score'].mean():.2f}",
    )
    metric_info(
        k2,
        f"High-Risk Queue (> {high_risk_threshold})",
        f"{len(high_risk_df):,}",
        f"{queue_share_pct:.2f}% of portfolio ({len(medium_risk_df):,} medium)",
    )
    metric_info(
        k3,
        "Fraud Capture Rate (Recall)",
        f"{capture_rate_high:.1f}%",
        f"{captured_frauds_high:,} of {total_actual_frauds:,} observed cases",
        help="Share of observed fraud customers assigned to the High-Risk tier at the active cutoff.",
    )
    metric_info(
        k4,
        "Alert Precision",
        f"{precision_high:.1f}%",
        f"{false_alarms_high:,} false alarms",
        help="Share of High-Risk queued customers with an observed fraud flag.",
    )

    chart_left, chart_right = st.columns(2)

    with chart_left:
        fig_hist = px.histogram(
            df_scores,
            x="active_risk_score",
            color="dynamic_risk_tier",
            nbins=25,
            category_orders={"dynamic_risk_tier": [TIER_LOW, TIER_MED, TIER_HIGH]},
            title=f"Out-of-Fold Score Distribution ({active_short_name})",
            labels={
                "active_risk_score": "Risk Score (0–100)",
                "dynamic_risk_tier": "Risk Tier",
                "count": "Customers",
            },
            color_discrete_map={
                TIER_LOW: COLOR_TEAL,
                TIER_MED: COLOR_AMBER_BRIGHT,
                TIER_HIGH: COLOR_CRIMSON,
            },
        )
        fig_hist.add_vline(
            x=medium_risk_threshold,
            line_dash="dot",
            line_color=COLOR_AMBER,
            annotation_text=f"Medium ({medium_risk_threshold})",
            annotation_position="top",
        )
        fig_hist.add_vline(
            x=high_risk_threshold,
            line_dash="dash",
            line_color=COLOR_CRIMSON,
            annotation_text=f"High ({high_risk_threshold})",
            annotation_position="top",
        )
        fig_hist.update_layout(yaxis_title="Customers")
        st.plotly_chart(style_plotly(fig_hist), width="stretch")

    with chart_right:
        df_imp_plot = df_imp_active.head(10).copy()
        df_imp_plot["feature_label"] = df_imp_plot["feature"].map(
            lambda col: FEATURE_LABELS.get(col, col)
        )
        df_imp_plot["importance_pct"] = df_imp_plot["importance"] * 100.0
        df_imp_plot = df_imp_plot.sort_values("importance_pct", ascending=True)

        fig_imp = px.bar(
            df_imp_plot,
            x="importance_pct",
            y="feature_label",
            orientation="h",
            text=df_imp_plot["importance_pct"].map(lambda v: f"{v:.1f}%"),
            title=f"Top 10 Feature Importance ({active_short_name})",
            labels={
                "importance_pct": "Mean Importance Across Folds (%)",
                "feature_label": "",
            },
            color_discrete_sequence=[COLOR_STEEL],
        )
        fig_imp.update_traces(textposition="outside", cliponaxis=False)
        fig_imp.update_layout(
            xaxis_range=[0, float(df_imp_plot["importance_pct"].max()) * 1.22]
        )
        st.plotly_chart(style_plotly(fig_imp), width="stretch")

    st.markdown("#### Customer Review Queue")
    f_col1, f_col2 = st.columns([2, 2])
    with f_col1:
        tier_filter = st.selectbox(
            "Filter Risk Tier",
            options=["All Tiers", TIER_HIGH, TIER_MED, TIER_LOW],
        )
    with f_col2:
        cust_search = st.text_input(
            "Search Customer ID",
            placeholder="e.g. CUST-00123…",
        )

    df_view = (
        df_scores
        if tier_filter == "All Tiers"
        else df_scores[df_scores["dynamic_risk_tier"] == tier_filter]
    )
    if cust_search.strip():
        df_view = df_view[
            df_view["customer_id"]
            .astype(str)
            .str.contains(cust_search.strip(), case=False, na=False)
        ]

    df_view = df_view.sort_values(
        ["active_risk_score", "customer_id"], ascending=[False, True]
    )

    display_cols = [
        "customer_id",
        "active_risk_score",
        "pre_decision_risk_score",
        "ongoing_risk_score",
        "dynamic_risk_tier",
        "target_fraud_label",
        "f7_max_device_shared_customers",
        "f8_max_ip_shared_customers",
        "f9_rapid_repeat_apps_24h",
        "f4_min_credit_score",
        "f5_max_dti_ratio",
        "f15_failed_trx_count",
        "f11_declined_apps_count",
    ]
    display_cols = [c for c in display_cols if c in df_view.columns]

    st.download_button(
        label=f"Export Filtered Queue CSV ({len(df_view):,} rows)",
        data=df_view[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"fraud_review_queue_{active_variant}.csv",
        mime="text/csv",
    )

    if df_view.empty:
        st.info("No customers match the active tier and search filter. Clear the search box or pick 'All Tiers'.")
    else:
        st.dataframe(
            df_view[display_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "customer_id": st.column_config.TextColumn("Customer ID"),
                "active_risk_score": st.column_config.ProgressColumn(
                    "Active Score",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                ),
                "pre_decision_risk_score": st.column_config.NumberColumn(
                    "Pre-Decision Score", format="%.2f"
                ),
                "ongoing_risk_score": st.column_config.NumberColumn(
                    "Ongoing Score", format="%.2f"
                ),
                "dynamic_risk_tier": st.column_config.TextColumn("Risk Tier"),
                "target_fraud_label": st.column_config.NumberColumn("Observed Fraud", format="%d"),
                "f7_max_device_shared_customers": st.column_config.NumberColumn("Shared Device", format="%d"),
                "f8_max_ip_shared_customers": st.column_config.NumberColumn("Shared IP", format="%d"),
                "f9_rapid_repeat_apps_24h": st.column_config.NumberColumn("Repeat ≤24h", format="%d"),
                "f4_min_credit_score": st.column_config.NumberColumn("Min Credit", format="%d"),
                "f5_max_dti_ratio": st.column_config.NumberColumn("Max DTI", format="%.2f"),
                "f15_failed_trx_count": st.column_config.NumberColumn("Failed Trx", format="%d"),
                "f11_declined_apps_count": st.column_config.NumberColumn("Declined Apps", format="%d"),
            },
        )

# ============================================================================
# TAB 2: TWO-WAY DISBURSEMENT RECONCILIATION
# ============================================================================
with tab2:
    st.subheader("Application-Level Two-Way Disbursement Reconciliation")

    approved_scope_df = df_recon[~df_recon["reconciliation_status"].isin(ORPHAN_STATUSES)]
    reconciled_df = approved_scope_df[
        approved_scope_df["reconciliation_status"].isin(RECONCILED_STATUSES)
    ]
    unauth_df = df_recon[df_recon["reconciliation_status"] == UNAUTH_STATUS]
    orphan_failed_df = df_recon[df_recon["reconciliation_status"] == ORPHAN_FAILED_STATUS]

    total_approved = float(df_recon["approved_amount"].sum())
    total_settled = float(df_recon["settled_disb_amount"].sum())
    unauth_amount = float(unauth_df["settled_disb_amount"].sum())
    orphan_failed_amount = float(orphan_failed_df["failed_disb_amount"].sum())
    reconciled_rate_pct = (
        len(reconciled_df) / len(approved_scope_df) * 100.0 if len(approved_scope_df) > 0 else 0.0
    )

    if len(unauth_df) > 0:
        st.error(
            f"**Audit Finding:** Two-way reconciliation matched **{len(reconciled_df):,} / "
            f"{len(approved_scope_df):,}** Approved applications (**{reconciled_rate_pct:.2f}%** "
            f"reconciled) and isolated **{len(unauth_df):,}** Unauthorized Disbursement cases "
            f"totalling **${unauth_amount:,.2f}** (plus **{len(orphan_failed_df):,}** Orphan Failed "
            f"attempts totalling **${orphan_failed_amount:,.2f}**)."
        )
    else:
        st.success(
            f"**Reconciliation Healthy:** {len(reconciled_df):,} / {len(approved_scope_df):,} "
            f"Approved applications reconciled ({reconciled_rate_pct:.2f}%)."
        )

    r1, r2, r3, r4 = st.columns(4)
    metric_info(
        r1,
        "Total Approved",
        format_usd_compact(total_approved),
        f"{len(approved_scope_df):,} applications",
        help=f"Exact total approved principal: ${total_approved:,.2f}",
    )
    metric_info(
        r2,
        "Settled Disbursement",
        format_usd_compact(total_settled),
        f"{total_settled / total_approved * 100.0 if total_approved else 0.0:.2f}% of approved",
        help=f"Exact settled disbursement volume (ties to GL): ${total_settled:,.2f}",
    )
    metric_info(
        r3,
        "Reconciled Rate",
        f"{reconciled_rate_pct:.2f}%",
        f"{len(approved_scope_df) - len(reconciled_df):,} approved exceptions",
    )
    metric_info(
        r4,
        "Unauthorized Disbursement",
        f"{len(unauth_df):,} cases",
        format_usd_compact(unauth_amount),
        help=f"Exact unapproved settled disbursements: ${unauth_amount:,.2f}",
    )

    use_log_scale = st.toggle(
        "Use logarithmic scale on variance chart",
        value=True,
        help="Compares multi-million pending balances against smaller over/under-disbursement variances.",
    )

    recon_summary = (
        df_recon.groupby("reconciliation_status", as_index=False)
        .agg(
            record_count=("recon_id", "count"),
            abs_variance=("unreconciled_variance", lambda s: float(s.abs().sum())),
        )
        .sort_values("record_count", ascending=True)
    )
    recon_summary["priority_group"] = recon_summary["reconciliation_status"].apply(
        lambda s: "Unauthorized (No Approval)"
        if s == UNAUTH_STATUS
        else ("Reconciled" if s in RECONCILED_STATUSES else "Exception / Review")
    )

    rc1, rc2 = st.columns(2)
    with rc1:
        fig_recon_cnt = px.bar(
            recon_summary,
            x="record_count",
            y="reconciliation_status",
            color="priority_group",
            orientation="h",
            text=recon_summary["record_count"].map(lambda v: f"{v:,}"),
            title="Application & Orphan Record Count by Status",
            labels={
                "record_count": "Records (Application / Orphan ID)",
                "reconciliation_status": "",
                "priority_group": "Group",
            },
            color_discrete_map={
                "Unauthorized (No Approval)": COLOR_CRIMSON,
                "Reconciled": COLOR_TEAL,
                "Exception / Review": COLOR_AMBER_BRIGHT,
            },
        )
        fig_recon_cnt.update_traces(textposition="outside", cliponaxis=False)
        fig_recon_cnt.update_layout(
            xaxis_range=[0, float(recon_summary["record_count"].max()) * 1.22]
        )
        st.plotly_chart(style_plotly(fig_recon_cnt), width="stretch")

    with rc2:
        recon_var_plot = recon_summary[recon_summary["abs_variance"] > 0].sort_values(
            "abs_variance", ascending=True
        )
        fig_recon_var = px.bar(
            recon_var_plot,
            x="abs_variance",
            y="reconciliation_status",
            color="priority_group",
            orientation="h",
            log_x=use_log_scale,
            text=recon_var_plot["abs_variance"].map(format_usd_compact),
            title="Absolute Unreconciled Variance by Status (USD)",
            labels={
                "abs_variance": "Absolute Variance (USD)"
                + (" — Log Scale" if use_log_scale else ""),
                "reconciliation_status": "",
                "priority_group": "Group",
            },
            color_discrete_map={
                "Unauthorized (No Approval)": COLOR_CRIMSON,
                "Exception / Review": COLOR_AMBER_BRIGHT,
            },
        )
        fig_recon_var.update_traces(textposition="outside", cliponaxis=False)
        if use_log_scale and not recon_var_plot.empty:
            min_v = float(recon_var_plot["abs_variance"].min())
            max_v = float(recon_var_plot["abs_variance"].max())
            fig_recon_var.update_xaxes(
                tickvals=[100_000, 300_000, 1_000_000, 3_000_000],
                ticktext=["$100K", "$300K", "$1M", "$3M"],
                minor_showgrid=False,
            )
            fig_recon_var.update_layout(
                xaxis_range=[math.log10(max(min_v * 0.65, 1.0)), math.log10(max_v * 2.1)]
            )
        elif not recon_var_plot.empty:
            fig_recon_var.update_layout(
                xaxis_range=[0, float(recon_var_plot["abs_variance"].max()) * 1.25]
            )
        st.plotly_chart(style_plotly(fig_recon_var), width="stretch")

    rf1, rf2 = st.columns([2, 2])
    with rf1:
        status_options = ["All Statuses"] + sorted(
            df_recon["reconciliation_status"].unique().tolist()
        )
        selected_status = st.selectbox("Filter Reconciliation Status", status_options)
    with rf2:
        recon_search = st.text_input(
            "Search Customer ID or Recon ID",
            placeholder="e.g. CUST-00123 or ORPHAN_TRX-…",
        )

    df_recon_view = (
        df_recon
        if selected_status == "All Statuses"
        else df_recon[df_recon["reconciliation_status"] == selected_status]
    )
    if recon_search.strip():
        needle = recon_search.strip()
        df_recon_view = df_recon_view[
            df_recon_view["customer_id"].astype(str).str.contains(needle, case=False, na=False)
            | df_recon_view["recon_id"].astype(str).str.contains(needle, case=False, na=False)
        ]

    st.download_button(
        label=f"Export Reconciliation Report CSV ({len(df_recon_view):,} rows)",
        data=df_recon_view.to_csv(index=False).encode("utf-8"),
        file_name="audit_reconciliation_report.csv",
        mime="text/csv",
    )

    if df_recon_view.empty:
        st.info("No reconciliation records match your filters. Reset status or clear the search input.")
    else:
        st.dataframe(
            df_recon_view,
            width="stretch",
            hide_index=True,
            column_config={
                "recon_id": st.column_config.TextColumn("Recon ID"),
                "application_id": st.column_config.TextColumn("Application ID"),
                "customer_id": st.column_config.TextColumn("Customer ID"),
                "approved_amount": st.column_config.NumberColumn("Approved (USD)", format="dollar"),
                "total_disb_trx": st.column_config.NumberColumn("Disb Trx", format="%d"),
                "success_disb_count": st.column_config.NumberColumn("Success", format="%d"),
                "failed_disb_count": st.column_config.NumberColumn("Failed", format="%d"),
                "settled_disb_amount": st.column_config.NumberColumn("Settled Disb (USD)", format="dollar"),
                "failed_disb_amount": st.column_config.NumberColumn("Failed Disb (USD)", format="dollar"),
                "unreconciled_variance": st.column_config.NumberColumn("Variance (USD)", format="dollar"),
                "reconciliation_status": st.column_config.TextColumn("Reconciliation Status"),
            },
        )

# ============================================================================
# TAB 3: COA JOURNAL MAPPING & FRAUD EXPOSURE
# ============================================================================
with tab3:
    st.subheader("COA Journal Mapping & Fraud Financial Exposure")

    posted_df = df_coa[df_coa["gl_posting_status"] == GL_POSTED]
    pending_df = df_coa[df_coa["gl_posting_status"] == GL_PENDING]
    excluded_df = df_coa[df_coa["gl_posting_status"] == GL_EXCLUDED]

    posted_debit = float(posted_df["total_debit"].sum())
    posted_credit = float(posted_df["total_credit"].sum())
    gl_balance_diff = abs(posted_debit - posted_credit)
    pending_amt = float(pending_df["total_nominal_amount"].sum())
    pending_trx = int(pending_df["total_transactions"].sum())
    excluded_amt = float(excluded_df["total_nominal_amount"].sum())
    excluded_trx = int(excluded_df["total_transactions"].sum())
    realized_fraud_amt = float(posted_df["flagged_fraud_amount"].sum())
    realized_fraud_cnt = int(posted_df["flagged_fraud_count"].sum())
    excluded_fraud_amt = float(excluded_df["flagged_fraud_amount"].sum())
    pending_fraud_amt = float(pending_df["flagged_fraud_amount"].sum())

    coa_disb_success = float(
        df_coa.loc[
            (df_coa["transaction_type"] == "Loan Disbursement")
            & (df_coa["transaction_status"] == "Success"),
            "total_debit",
        ].sum()
    )
    recon_coa_diff = abs(float(df_recon["settled_disb_amount"].sum()) - coa_disb_success)

    pending_types = ", ".join(sorted(pending_df["transaction_type"].unique().tolist())) or "None"
    st.warning(
        f"**Accounting Control Status:** GL double-entry is balanced "
        f"(**Dr = Cr = ${posted_debit:,.2f}**, diff **${gl_balance_diff:.2f}**; "
        f"Recon-to-COA disbursement tie-out diff **${recon_coa_diff:.2f}**). "
        f"**{pending_trx:,}** settled `{pending_types}` transactions (**${pending_amt:,.2f}**) "
        f"are quarantined as **{GL_PENDING}**, and **{excluded_trx:,}** `Failed` transactions "
        f"(**${excluded_amt:,.2f}**) are **{GL_EXCLUDED}**."
    )

    c1, c2, c3, c4 = st.columns(4)
    metric_info(
        c1,
        "Posted to GL (Dr = Cr)",
        format_usd_compact(posted_debit),
        f"{int(posted_df['total_transactions'].sum()):,} settled trx",
        help=f"Exact GL Debit = ${posted_debit:,.2f} | Credit = ${posted_credit:,.2f}",
    )
    metric_info(
        c2,
        "Pending GL Mapping",
        format_usd_compact(pending_amt),
        f"{pending_trx:,} unmapped trx",
        help=f"Exact unmapped nominal held out of GL postings: ${pending_amt:,.2f}",
    )
    metric_info(
        c3,
        "Excluded from GL (Failed)",
        format_usd_compact(excluded_amt),
        f"{excluded_trx:,} failed trx",
        help=f"Exact non-settled transaction volume excluded from GL: ${excluded_amt:,.2f}",
    )
    metric_info(
        c4,
        "Realized Fraud in GL",
        format_usd_compact(realized_fraud_amt),
        f"{realized_fraud_cnt:,} flagged posted trx",
        help=f"Flagged fraud transactions posted to GL: ${realized_fraud_amt:,.2f}",
    )

    coa_ctrl_left, coa_ctrl_right = st.columns([3, 2])
    with coa_ctrl_left:
        status_choices = [GL_POSTED, GL_PENDING, GL_EXCLUDED]
        available_statuses = [s for s in status_choices if s in df_coa["gl_posting_status"].values]
        gl_filter = st.radio(
            "Filter GL Posting Status",
            options=["All GL Statuses"] + available_statuses,
            horizontal=True,
        )
    with coa_ctrl_right:
        use_coa_log_scale = st.toggle(
            "Use logarithmic scale for fraud exposure",
            value=True,
            help="Makes smaller transaction channels (including unmapped Fee Adjustment) legible alongside Loan Disbursement.",
        )

    df_coa_view = (
        df_coa
        if gl_filter == "All GL Statuses"
        else df_coa[df_coa["gl_posting_status"] == gl_filter]
    )

    coa_left, coa_right = st.columns([3, 2])
    with coa_left:
        fig_coa = px.bar(
            df_coa_view,
            x="transaction_type",
            y="flagged_fraud_amount",
            color="transaction_status",
            barmode="group",
            log_y=use_coa_log_scale,
            text=df_coa_view["flagged_fraud_amount"].map(
                lambda v: format_usd_compact(v) if v > 0 else ""
            ),
            title="Flagged Fraud Exposure by Transaction Type & Status (USD)",
            labels={
                "transaction_type": "Transaction Type",
                "flagged_fraud_amount": "Flagged Fraud Amount (USD)"
                + (" — Log Scale" if use_coa_log_scale else ""),
                "transaction_status": "Status",
            },
            color_discrete_map={"Success": COLOR_CRIMSON, "Failed": COLOR_SLATE},
        )
        fig_coa.update_traces(
            textposition="outside",
            textfont=dict(size=10),
            cliponaxis=False,
        )
        if use_coa_log_scale:
            pos_vals = df_coa_view.loc[
                df_coa_view["flagged_fraud_amount"] > 0, "flagged_fraud_amount"
            ]
            if not pos_vals.empty:
                min_pos = float(pos_vals.min())
                max_pos = float(pos_vals.max())
                cand_ticks = [
                    (10, "$10"),
                    (100, "$100"),
                    (1_000, "$1K"),
                    (10_000, "$10K"),
                    (100_000, "$100K"),
                    (1_000_000, "$1M"),
                    (10_000_000, "$10M"),
                ]
                chosen = [
                    (v, lbl) for v, lbl in cand_ticks if min_pos * 0.4 <= v <= max_pos * 3.0
                ]
                if chosen:
                    fig_coa.update_yaxes(
                        tickvals=[v for v, _ in chosen],
                        ticktext=[lbl for _, lbl in chosen],
                        minor_showgrid=False,
                    )
                fig_coa.update_layout(
                    yaxis_range=[math.log10(max(min_pos * 0.5, 1.0)), math.log10(max_pos * 2.8)]
                )
        fig_coa.update_xaxes(tickangle=-20)
        st.plotly_chart(style_plotly(fig_coa), width="stretch")

    with coa_right:
        donut_rows = [
            {"Category": "Prevented / Excluded (Failed)", "Amount": excluded_fraud_amt},
            {"Category": "Realized in GL (Success)", "Amount": realized_fraud_amt},
        ]
        if pending_fraud_amt > 0:
            donut_rows.append(
                {"Category": "Pending GL Mapping", "Amount": pending_fraud_amt}
            )
        fraud_split_df = pd.DataFrame(donut_rows)

        fig_donut = px.pie(
            fraud_split_df,
            names="Category",
            values="Amount",
            hole=0.55,
            title="Fraud Exposure Split by GL Status",
            color="Category",
            color_discrete_map={
                "Prevented / Excluded (Failed)": COLOR_TEAL,
                "Realized in GL (Success)": COLOR_CRIMSON,
                "Pending GL Mapping": COLOR_AMBER_BRIGHT,
            },
        )
        fig_donut.update_traces(
            textposition="inside",
            textinfo="percent",
            hovertemplate="%{label}<br>$%{value:,.2f} (%{percent})<extra></extra>",
        )
        st.plotly_chart(style_plotly(fig_donut), width="stretch")
        if pending_fraud_amt > 0:
            total_fraud_amt = excluded_fraud_amt + realized_fraud_amt + pending_fraud_amt
            pending_share_pct = (
                pending_fraud_amt / total_fraud_amt * 100.0 if total_fraud_amt > 0 else 0.0
            )
            st.caption(
                f"Note: Pending GL Mapping (${pending_fraud_amt:,.2f} / "
                f"{pending_share_pct:.3f}%) is quarantined and too small to render visibly at scale."
            )

    st.download_button(
        label=f"Export COA Summary CSV ({len(df_coa_view):,} rows)",
        data=df_coa_view.to_csv(index=False).encode("utf-8"),
        file_name="summary_coa_audit.csv",
        mime="text/csv",
    )

    if df_coa_view.empty:
        st.info("No COA rows match the selected GL posting status.")
    else:
        coa_table_height = 530 if len(df_coa_view) >= 12 else "auto"
        st.dataframe(
            df_coa_view,
            width="stretch",
            height=coa_table_height,
            hide_index=True,
            column_config={
                "transaction_type": st.column_config.TextColumn("Transaction Type"),
                "transaction_status": st.column_config.TextColumn("Status"),
                "gl_posting_status": st.column_config.TextColumn("GL Posting Status"),
                "debit_account": st.column_config.TextColumn("Debit Account"),
                "credit_account": st.column_config.TextColumn("Credit Account"),
                "coa_journal_mapping": st.column_config.TextColumn("Journal Entry Mapping"),
                "total_transactions": st.column_config.NumberColumn("Trx Count", format="%d"),
                "total_nominal_amount": st.column_config.NumberColumn("Nominal (USD)", format="dollar"),
                "total_debit": st.column_config.NumberColumn("Total Debit (USD)", format="dollar"),
                "total_credit": st.column_config.NumberColumn("Total Credit (USD)", format="dollar"),
                "flagged_fraud_count": st.column_config.NumberColumn("Fraud Trx", format="%d"),
                "flagged_fraud_amount": st.column_config.NumberColumn("Fraud Exposure (USD)", format="dollar"),
            },
        )

# ============================================================================
# TAB 4: CUSTOMER & APPLICATION AUDIT LOOKUP
# ============================================================================
with tab4:
    st.subheader("Customer & Application Audit Lookup")
    st.caption(
        "Inspect a single customer's Pre-Decision vs. Ongoing risk scores, behavioral indicators, "
        "application-level disbursement reconciliation records, and recommended next actions."
    )

    lookup_mode = st.radio(
        "Lookup Mode",
        options=[
            "Top 50 High-Risk Customers",
            "All Unauthorized Disbursements",
            "Manual Customer ID",
        ],
        horizontal=True,
    )

    selected_cust: str | None = None
    if lookup_mode == "Top 50 High-Risk Customers":
        top_hr_ids = (
            df_scores.sort_values(
                ["active_risk_score", "customer_id"], ascending=[False, True]
            )["customer_id"]
            .head(50)
            .astype(str)
            .tolist()
        )
        selected_cust = st.selectbox(
            f"Select High-Risk Customer ({active_short_name})",
            options=top_hr_ids,
        )
    elif lookup_mode == "All Unauthorized Disbursements":
        unauth_cust_df = (
            df_recon[df_recon["reconciliation_status"] == UNAUTH_STATUS]
            .groupby("customer_id", as_index=False)["settled_disb_amount"]
            .sum()
            .sort_values(["settled_disb_amount", "customer_id"], ascending=[False, True])
        )
        unauth_ids = unauth_cust_df["customer_id"].astype(str).tolist()
        if unauth_ids:
            selected_cust = st.selectbox(
                f"Select Unauthorized Disbursement Customer ({len(unauth_ids):,} customers)",
                options=unauth_ids,
            )
        else:
            st.success("No Unauthorized Disbursement customers found in the dataset.")
    else:
        default_cid = (
            str(df_scores.sort_values("active_risk_score", ascending=False)["customer_id"].iloc[0])
            if not df_scores.empty
            else ""
        )
        manual_val = st.text_input(
            "Enter Customer ID",
            value=default_cid,
            placeholder="e.g. CUST-00123…",
        ).strip()
        if manual_val:
            selected_cust = manual_val.upper()

    if selected_cust:
        score_match = df_scores[
            df_scores["customer_id"].astype(str).str.upper() == selected_cust.upper()
        ]
        recon_match = df_recon[
            df_recon["customer_id"].astype(str).str.upper() == selected_cust.upper()
        ]

        if score_match.empty and recon_match.empty:
            st.warning(
                f"Customer ID `{selected_cust}` was not found in either fraud scores or reconciliation records. "
                "Verify the ID format (e.g. `CUST-00001`)."
            )
        else:
            left_col, right_col = st.columns([1.05, 1.35])

            with left_col:
                st.markdown(f"#### Risk Profile: `{selected_cust}`")
                if not score_match.empty:
                    row_s = score_match.iloc[0]
                    active_val = float(row_s["active_risk_score"])
                    pre_val = float(row_s["pre_decision_risk_score"])
                    ong_val = float(row_s["ongoing_risk_score"])
                    tier_val = str(row_s["dynamic_risk_tier"])

                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=active_val,
                            number={"valueformat": ".2f"},
                            title={"text": f"{active_short_name} Score — {tier_val}"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": "#14B8A6"},
                                "bgcolor": "rgba(0,0,0,0)",
                                "steps": [
                                    {
                                        "range": [0, medium_risk_threshold],
                                        "color": "rgba(16, 185, 129, 0.20)",
                                    },
                                    {
                                        "range": [medium_risk_threshold, high_risk_threshold],
                                        "color": "rgba(245, 158, 11, 0.22)",
                                    },
                                    {
                                        "range": [high_risk_threshold, 100],
                                        "color": "rgba(239, 68, 68, 0.24)",
                                    },
                                ],
                                "threshold": {
                                    "line": {"color": "#EF4444", "width": 3},
                                    "thickness": 0.75,
                                    "value": high_risk_threshold,
                                },
                            },
                        )
                    )
                    fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=52, b=8))
                    st.plotly_chart(style_plotly(fig_gauge, height=250), width="stretch")

                    sc1, sc2 = st.columns(2)
                    sc1.metric("Pre-Decision Score", f"{pre_val:.2f}")
                    sc2.metric(
                        "Ongoing Monitoring Score",
                        f"{ong_val:.2f}",
                        f"{ong_val - pre_val:+.2f} vs Pre-Decision",
                        delta_color="off",
                    )

                    ind1, ind2, ind3 = st.columns(3)
                    ind1.metric("Shared Device Cust", f"{int(row_s['f7_max_device_shared_customers'])}")
                    ind2.metric("Shared IP Cust", f"{int(row_s['f8_max_ip_shared_customers'])}")
                    ind3.metric("Rapid Repeat ≤24h", f"{int(row_s['f9_rapid_repeat_apps_24h'])}")

                    ind4, ind5, ind6 = st.columns(3)
                    ind4.metric("Min Credit Score", f"{int(row_s['f4_min_credit_score'])}")
                    ind5.metric("Max DTI Ratio", f"{float(row_s['f5_max_dti_ratio']):.2f}")
                    ind6.metric("Loan-to-Income", f"{float(row_s['f6_loan_to_income_ratio']):.2f}x")

                    ind7, ind8, ind9 = st.columns(3)
                    ind7.metric("Failed Trx", f"{int(row_s['f15_failed_trx_count'])}")
                    ind8.metric("Declined Apps", f"{int(row_s['f11_declined_apps_count'])}")
                    ind9.metric(
                        "Observed Fraud",
                        "Yes (1)" if int(row_s["target_fraud_label"]) == 1 else "No (0)",
                    )
                else:
                    st.error(
                        "No loan application record exists for this customer, yet disbursement records were found."
                    )

            with right_col:
                st.markdown("#### Application-Level Reconciliation Records")
                if not recon_match.empty:
                    statuses = recon_match["reconciliation_status"].astype(str).tolist()
                    if any(s == UNAUTH_STATUS for s in statuses):
                        st.error(
                            f"Unauthorized disbursement detected among {len(recon_match):,} "
                            "reconciliation record(s)."
                        )
                    elif all(s in RECONCILED_STATUSES for s in statuses):
                        st.success(
                            f"All {len(recon_match):,} reconciliation record(s) are reconciled."
                        )
                    else:
                        st.warning(
                            f"{len(recon_match):,} reconciliation record(s) include one or more "
                            "exceptions requiring review."
                        )

                    recon_lookup_cols = [c for c in recon_match.columns if c != "customer_id"]
                    st.dataframe(
                        recon_match[recon_lookup_cols],
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "recon_id": st.column_config.TextColumn("Recon ID"),
                            "application_id": st.column_config.TextColumn("Application ID"),
                            "approved_amount": st.column_config.NumberColumn("Approved", format="dollar"),
                            "total_disb_trx": st.column_config.NumberColumn("Disb Trx", format="%d"),
                            "success_disb_count": st.column_config.NumberColumn("Success", format="%d"),
                            "failed_disb_count": st.column_config.NumberColumn("Failed", format="%d"),
                            "settled_disb_amount": st.column_config.NumberColumn("Settled Disb", format="dollar"),
                            "failed_disb_amount": st.column_config.NumberColumn("Failed Disb", format="dollar"),
                            "unreconciled_variance": st.column_config.NumberColumn("Variance", format="dollar"),
                            "reconciliation_status": st.column_config.TextColumn("Status"),
                        },
                    )
                else:
                    st.info("No Approved applications or Loan Disbursement transactions found for this customer.")

                # Structured, rule-driven next-step audit recommendations
                actions: list[str] = []
                if not recon_match.empty:
                    r_statuses = set(recon_match["reconciliation_status"].astype(str))
                    if UNAUTH_STATUS in r_statuses:
                        actions.append(
                            "**Escalate to Finance & Internal Audit:** Confirm funding authorization and trace "
                            "the payment-gateway release for disbursements lacking an Approved application ID."
                        )
                    if "Over-Disbursement" in r_statuses:
                        actions.append(
                            "**Recover Excess Principal:** Open duplicate/excess payout recovery workflow and "
                            "reconcile settlement batch logs."
                        )
                    if "Under-Disbursement" in r_statuses:
                        actions.append(
                            "**Verify Partial Payout:** Confirm whether the remaining approved balance is queued "
                            "for tranche release or requires borrower adjustment."
                        )
                    if "Disbursement Failed (Re-trigger Required)" in r_statuses:
                        actions.append(
                            "**Validate Beneficiary Account:** Review bank failure codes before authorizing a "
                            "manual disbursement retry."
                        )
                    if "Unrecorded / Pending Disbursement" in r_statuses:
                        actions.append(
                            "**Check Settlement Cut-Off:** Confirm whether the approved loan is awaiting next-batch "
                            "disbursement posting."
                        )
                    if ORPHAN_FAILED_STATUS in r_statuses:
                        actions.append(
                            "**Investigate Orphan Attempt:** Review gateway access logs for the failed disbursement "
                            "attempt with no linked Approved application."
                        )

                if not score_match.empty:
                    row_s = score_match.iloc[0]
                    active_val = float(row_s["active_risk_score"])
                    if active_val > high_risk_threshold:
                        actions.append(
                            f"**Hold / Place Under Fraud Audit:** Active score ({active_val:.2f}) exceeds the "
                            f"High-Risk cutoff ({high_risk_threshold}); pause new disbursements pending review."
                        )
                    elif active_val > medium_risk_threshold:
                        actions.append(
                            f"**Queue for Manual KYC Review:** Active score ({active_val:.2f}) falls in the "
                            f"Medium-Risk band ({medium_risk_threshold}–{high_risk_threshold})."
                        )
                    if (
                        int(row_s["f7_max_device_shared_customers"]) >= 3
                        or int(row_s["f8_max_ip_shared_customers"]) >= 4
                    ):
                        actions.append(
                            "**Run Entity-Link Investigation:** Customer shares a device or IP cluster with "
                            "multiple other applicants; inspect linked accounts for ring activity."
                        )
                    if int(row_s["f15_failed_trx_count"]) > 0:
                        actions.append(
                            f"**Review Failed Transactions:** {int(row_s['f15_failed_trx_count'])} failed "
                            "transaction(s) observed — verify whether attempts reflect card/account probing or "
                            "benign payment friction."
                        )

                if not actions:
                    actions.append(
                        "**Standard Monitoring:** No elevated fraud indicators or reconciliation exceptions "
                        "at the current thresholds."
                    )

                st.markdown("#### Recommended Audit Actions")
                for act in actions:
                    st.markdown(f"- {act}")
