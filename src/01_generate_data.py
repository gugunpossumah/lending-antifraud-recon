"""Deterministic, relationally linked synthetic lending & fraud dataset generator (v2.0).

Reads parameters from ``config/data_gen_config.yaml``, produces:
- ``data/raw/loan_applications.csv``
- ``data/raw/transactions.csv``
- ``docs/data_audit_profile.md``

Enforces referential integrity and anti-leakage guardrails via assertions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "data_gen_config.yaml"

INFLOW_TYPES = {"Loan Disbursement", "Deposit"}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def calibrate_intercept(
    linear_base: np.ndarray,
    target_rate: float,
    lo: float = -20.0,
    hi: float = 20.0,
    iters: int = 60,
) -> float:
    """Find intercept b such that mean(sigmoid(linear_base + b)) ~= target_rate."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float(np.mean(sigmoid(linear_base + mid))) < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_unique_ips(indices: np.ndarray, first_octet: int) -> list[str]:
    ips: list[str] = []
    for raw in indices:
        idx = int(raw)
        o2 = 1 + (idx // 60000)
        o3 = 1 + ((idx // 240) % 250)
        o4 = 1 + (idx % 240)
        ips.append(f"{first_octet}.{o2}.{o3}.{o4}")
    return ips


def sample_app_counts(rng: np.random.Generator, pop_cfg: dict[str, Any]) -> np.ndarray:
    n_cust = int(pop_cfg["num_customers"])
    n_apps = int(pop_cfg["num_applications"])
    min_a = int(pop_cfg["min_apps_per_customer"])
    max_a = int(pop_cfg["max_apps_per_customer"])
    weights = np.asarray(pop_cfg["extra_app_weights"], dtype=float)
    weights /= weights.sum()

    counts = min_a + rng.choice(len(weights), size=n_cust, p=weights)
    counts = np.clip(counts, min_a, max_a)

    diff = n_apps - int(counts.sum())
    while diff > 0:
        eligible = np.flatnonzero(counts < max_a)
        step = min(diff, len(eligible))
        chosen = rng.choice(eligible, size=step, replace=False)
        counts[chosen] += 1
        diff -= step
    while diff < 0:
        eligible = np.flatnonzero(counts > min_a)
        step = min(-diff, len(eligible))
        chosen = rng.choice(eligible, size=step, replace=False)
        counts[chosen] -= 1
        diff += step
    return counts


def assign_shared_identifiers(
    rng: np.random.Generator,
    n_cust: int,
    app_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Assign primary device IDs and IPs with controlled shared clusters."""
    devices = np.array([f"DEV-{i + 1:06d}" for i in range(n_cust)], dtype=object)
    ips = np.array(make_unique_ips(np.arange(n_cust), first_octet=103), dtype=object)

    # Shared device clusters (3–7 distinct customers each)
    n_dev_clu = int(app_cfg["shared_device_clusters"])
    dev_min = int(app_cfg["shared_device_size_min"])
    dev_max = int(app_cfg["shared_device_size_max"])
    dev_sizes = rng.integers(dev_min, dev_max + 1, size=n_dev_clu)
    total_dev_members = int(dev_sizes.sum())
    dev_members = rng.choice(n_cust, size=total_dev_members, replace=False)

    dev_clu_customer_mask = np.zeros(n_cust, dtype=bool)
    pos = 0
    for k, sz in enumerate(dev_sizes):
        members = dev_members[pos : pos + int(sz)]
        pos += int(sz)
        devices[members] = f"DEV-CLU-{k + 1:04d}"
        dev_clu_customer_mask[members] = True

    # Shared IP clusters (4–10 distinct customers each), with partial overlap into device clusters
    n_ip_clu = int(app_cfg["shared_ip_clusters"])
    ip_min = int(app_cfg["shared_ip_size_min"])
    ip_max = int(app_cfg["shared_ip_size_max"])
    ip_sizes = rng.integers(ip_min, ip_max + 1, size=n_ip_clu)
    total_ip_members = int(ip_sizes.sum())

    overlap_prob = float(app_cfg["shared_ip_overlap_prob"])
    dev_clu_idxs = np.flatnonzero(dev_clu_customer_mask)
    non_dev_idxs = np.flatnonzero(~dev_clu_customer_mask)
    n_overlap = min(int(round(len(dev_clu_idxs) * overlap_prob)), total_ip_members)
    overlap_members = rng.choice(dev_clu_idxs, size=n_overlap, replace=False)
    other_members = rng.choice(non_dev_idxs, size=total_ip_members - n_overlap, replace=False)
    ip_members = np.concatenate([overlap_members, other_members])
    rng.shuffle(ip_members)

    pos = 0
    for k, sz in enumerate(ip_sizes):
        members = ip_members[pos : pos + int(sz)]
        pos += int(sz)
        o3 = 1 + (k // 240)
        o4 = 1 + (k % 240)
        ips[members] = f"103.200.{o3}.{o4}"

    return devices, ips


def random_timestamp_in_window(
    rng: np.random.Generator,
    start_sec: int,
    num_days: int,
    late_night_prob: float,
    late_night_end_hour: int,
) -> int:
    day = int(rng.integers(0, num_days))
    if rng.random() < late_night_prob:
        hour = int(rng.integers(0, late_night_end_hour + 1))
    else:
        hour = int(rng.integers(late_night_end_hour + 1, 24))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return start_sec + day * 86400 + hour * 3600 + minute * 60 + second


def generate_customers_and_applications(
    rng: np.random.Generator,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pop_cfg = cfg["population"]
    app_cfg = cfg["applications"]
    fraud_cfg = cfg["fraud_dgp"]

    n_cust = int(pop_cfg["num_customers"])
    start_ts = pd.Timestamp(f"{pop_cfg['date_start']} 00:00:00")
    end_ts = pd.Timestamp(f"{pop_cfg['date_end']} 23:59:59")
    start_sec = int(start_ts.value // 10**9)
    end_sec = int(end_ts.value // 10**9)
    num_days = int((end_ts.normalize() - start_ts.normalize()).days) + 1

    customer_ids = np.array([f"CUST-{i + 1:05d}" for i in range(n_cust)], dtype=object)
    primary_devices, primary_ips = assign_shared_identifiers(rng, n_cust, app_cfg)

    monthly_income = np.round(
        np.clip(
            rng.lognormal(
                mean=float(app_cfg["monthly_income_log_mean"]),
                sigma=float(app_cfg["monthly_income_log_std"]),
                size=n_cust,
            ),
            float(app_cfg["monthly_income_min"]),
            float(app_cfg["monthly_income_max"]),
        ),
        2,
    )
    base_credit = np.clip(
        rng.normal(
            loc=float(app_cfg["credit_score_mean"]),
            scale=float(app_cfg["credit_score_std"]),
            size=n_cust,
        ),
        int(app_cfg["credit_score_min"]),
        int(app_cfg["credit_score_max"]),
    )

    counts = sample_app_counts(rng, pop_cfg)
    alt_dev_pool = np.array([f"DEV-ALT-{i + 1:06d}" for i in range(n_cust)], dtype=object)
    alt_ip_pool = np.array(make_unique_ips(np.arange(n_cust), first_octet=104), dtype=object)

    late_night_prob = float(app_cfg["late_night_prob"])
    late_night_end = int(fraud_cfg["thresholds"]["late_night_end_hour"])
    rapid_prob = float(app_cfg["rapid_repeat_prob"])
    rapid_max_sec = int(fraud_cfg["thresholds"]["rapid_repeat_hours"]) * 3600
    lti_spike_prob = float(app_cfg["high_lti_spike_prob"])
    loan_min = float(app_cfg["loan_amount_min"])
    loan_max = float(app_cfg["loan_amount_max"])
    cs_min = int(app_cfg["credit_score_min"])
    cs_max = int(app_cfg["credit_score_max"])
    dti_min = float(app_cfg["dti_min"])
    dti_max = float(app_cfg["dti_max"])
    alt_app_dev_prob = float(app_cfg["alt_app_device_prob"])
    alt_app_ip_prob = float(app_cfg["alt_app_ip_prob"])

    rows_cust_idx: list[int] = []
    rows_ts_sec: list[int] = []
    rows_loan: list[float] = []
    rows_inc: list[float] = []
    rows_cs: list[int] = []
    rows_dti: list[float] = []
    rows_dev: list[str] = []
    rows_ip: list[str] = []

    for i in range(n_cust):
        k = int(counts[i])
        app_secs: list[int] = []
        first_s = random_timestamp_in_window(rng, start_sec, num_days, late_night_prob, late_night_end)
        app_secs.append(first_s)
        for _ in range(1, k):
            if rng.random() < rapid_prob:
                delta = int(rng.integers(300, rapid_max_sec))
                cand = app_secs[-1] + delta
                if cand > end_sec:
                    cand = max(start_sec, app_secs[-1] - delta)
                app_secs.append(cand)
            else:
                app_secs.append(
                    random_timestamp_in_window(rng, start_sec, num_days, late_night_prob, late_night_end)
                )
        app_secs.sort()

        inc = float(monthly_income[i])
        for ts_s in app_secs:
            if rng.random() < lti_spike_prob:
                amt = inc * float(rng.uniform(6.2, 10.5))
            else:
                amt = inc * float(rng.uniform(0.8, 4.5))
            amt = round(float(np.clip(amt, loan_min, loan_max)), 2)

            cs = int(np.clip(round(base_credit[i] + rng.uniform(-12.0, 12.0)), cs_min, cs_max))
            dti_base = 0.52 - 0.0005 * (cs - 500)
            dti = round(float(np.clip(dti_base + rng.normal(0.0, 0.11), dti_min, dti_max)), 4)

            dev = str(alt_dev_pool[i]) if rng.random() < alt_app_dev_prob else str(primary_devices[i])
            ip = str(alt_ip_pool[i]) if rng.random() < alt_app_ip_prob else str(primary_ips[i])

            rows_cust_idx.append(i)
            rows_ts_sec.append(ts_s)
            rows_loan.append(amt)
            rows_inc.append(inc)
            rows_cs.append(cs)
            rows_dti.append(dti)
            rows_dev.append(dev)
            rows_ip.append(ip)

    apps_df = pd.DataFrame(
        {
            "customer_idx": rows_cust_idx,
            "customer_id": customer_ids[rows_cust_idx],
            "apply_timestamp": pd.to_datetime(rows_ts_sec, unit="s"),
            "loan_amount_requested": rows_loan,
            "monthly_income": rows_inc,
            "credit_score": rows_cs,
            "debt_to_income_ratio": rows_dti,
            "device_id": rows_dev,
            "ip_address": rows_ip,
        }
    )
    apps_df = apps_df.sort_values(["apply_timestamp", "customer_id"], kind="mergesort").reset_index(drop=True)
    apps_df.insert(0, "application_id", [f"APP-{i + 1:06d}" for i in range(len(apps_df))])

    customers_df = pd.DataFrame(
        {
            "customer_idx": np.arange(n_cust),
            "customer_id": customer_ids,
            "monthly_income": monthly_income,
            "primary_device_id": primary_devices,
            "primary_ip_address": primary_ips,
            "alt_device_id": alt_dev_pool,
            "alt_ip_address": alt_ip_pool,
        }
    )

    time_bounds = {"start_ts": start_ts, "end_ts": end_ts, "start_sec": start_sec, "end_sec": end_sec, "num_days": num_days}
    return customers_df, apps_df, time_bounds


def compute_pre_decision_signals(apps_df: pd.DataFrame, customers_df: pd.DataFrame, fraud_cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute the 6 pre-decision customer-level behavioral & credit signals from loan_applications."""
    th = fraud_cfg["thresholds"]
    dev_min = int(th["shared_device_min_customers"])
    ip_min = int(th["shared_ip_min_customers"])
    high_lti_th = float(th["high_lti_ratio"])
    low_cs_th = int(th["low_credit_score"])
    high_dti_th = float(th["high_dti_ratio"])
    rapid_sec = float(th["rapid_repeat_hours"]) * 3600.0
    late_end = int(th["late_night_end_hour"])

    dev_cust_counts = apps_df.groupby("device_id")["customer_id"].nunique()
    shared_devs = set(dev_cust_counts[dev_cust_counts >= dev_min].index)

    ip_cust_counts = apps_df.groupby("ip_address")["customer_id"].nunique()
    shared_ips = set(ip_cust_counts[ip_cust_counts >= ip_min].index)

    tmp = apps_df[
        ["customer_id", "apply_timestamp", "loan_amount_requested", "monthly_income", "credit_score", "debt_to_income_ratio", "device_id", "ip_address"]
    ].copy()
    tmp["shared_device_cluster"] = tmp["device_id"].isin(shared_devs).astype(int)
    tmp["shared_ip_burst"] = tmp["ip_address"].isin(shared_ips).astype(int)
    tmp["high_lti_spike"] = ((tmp["loan_amount_requested"] / tmp["monthly_income"]) > high_lti_th).astype(int)
    tmp["low_credit_high_dti"] = (
        (tmp["credit_score"] < low_cs_th) & (tmp["debt_to_income_ratio"] > high_dti_th)
    ).astype(int)
    tmp["late_night_app"] = (tmp["apply_timestamp"].dt.hour <= late_end).astype(int)

    tmp_sorted = tmp.sort_values(["customer_id", "apply_timestamp"], kind="mergesort")
    diff_sec = tmp_sorted.groupby("customer_id")["apply_timestamp"].diff().dt.total_seconds()
    tmp_sorted["rapid_repeat_app"] = (diff_sec <= rapid_sec).fillna(False).astype(int)

    signal_cols = [
        "shared_device_cluster",
        "shared_ip_burst",
        "high_lti_spike",
        "low_credit_high_dti",
        "rapid_repeat_app",
        "late_night_app",
    ]
    cust_signals = tmp_sorted.groupby("customer_id", as_index=False)[signal_cols].max()
    out = customers_df[["customer_id"]].merge(cust_signals, on="customer_id", how="left")
    for col in signal_cols:
        out[col] = out[col].fillna(0).astype(int)
    return out


def assign_fraud_and_decisions(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    cust_signals: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fraud_cfg = cfg["fraud_dgp"]
    uw_cfg = cfg["underwriting_model"]
    target_approved = float(cfg["applications"]["target_approved_rate"])

    # Logistic fraud probability over pre-decision behavioral/credit signals + noise
    weights = fraud_cfg["weights"]
    linear_base = np.zeros(len(cust_signals), dtype=float)
    for col, w in weights.items():
        linear_base += float(w) * cust_signals[col].to_numpy(dtype=float)
    linear_base += rng.normal(0.0, float(fraud_cfg["noise_std"]), size=len(cust_signals))

    fraud_intercept = calibrate_intercept(linear_base, float(fraud_cfg["target_customer_fraud_rate"]))
    fraud_prob = sigmoid(linear_base + fraud_intercept)
    is_fraud = (rng.random(len(cust_signals)) < fraud_prob).astype(int)

    customers_df = customers_df.copy()
    customers_df["fraud_prob"] = np.round(fraud_prob, 6)
    customers_df["is_fraud_customer"] = is_fraud

    # Fraud modality: app_only / trx_only / both
    mod_cfg = fraud_cfg["modality_probs"]
    mod_names = ["app_only", "trx_only", "both"]
    mod_probs = np.array([mod_cfg[m] for m in mod_names], dtype=float)
    mod_probs /= mod_probs.sum()
    modalities = np.full(len(customers_df), "none", dtype=object)
    fraud_idxs = np.flatnonzero(is_fraud == 1)
    modalities[fraud_idxs] = rng.choice(mod_names, size=len(fraud_idxs), p=mod_probs)
    customers_df["fraud_modality"] = modalities

    # Independent underwriting decision (no direct use of fraud label)
    lti = apps_df["loan_amount_requested"].to_numpy() / apps_df["monthly_income"].to_numpy()
    uw_base = (
        float(uw_cfg["credit_score_weight"]) * (apps_df["credit_score"].to_numpy() - 650.0)
        + float(uw_cfg["dti_weight"]) * (apps_df["debt_to_income_ratio"].to_numpy() - 0.35)
        + float(uw_cfg["lti_weight"]) * (lti - 3.0)
        + rng.normal(0.0, float(uw_cfg["noise_std"]), size=len(apps_df))
    )
    uw_intercept = calibrate_intercept(uw_base, target_approved)
    approved_mask = rng.random(len(apps_df)) < sigmoid(uw_base + uw_intercept)

    apps_df = apps_df.copy()
    apps_df["loan_status"] = np.where(approved_mask, "Approved", "Declined")

    # Assign app_fraud_flag blind to loan_status so Declined apps contain both fraud & non-fraud
    app_fraud_flag = np.zeros(len(apps_df), dtype=int)
    app_eligible_cids = sorted(
        customers_df.loc[customers_df["fraud_modality"].isin(["app_only", "both"]), "customer_id"].tolist()
    )
    app_flag_prob = float(fraud_cfg["fraud_app_flag_prob"])
    grouped_indices = apps_df.groupby("customer_id").indices
    for cid in app_eligible_cids:
        idxs = grouped_indices[cid]
        picks = rng.random(len(idxs)) < app_flag_prob
        if not picks.any():
            picks[int(rng.integers(0, len(idxs)))] = True
        app_fraud_flag[idxs[picks]] = 1
    apps_df["app_fraud_flag"] = app_fraud_flag

    return customers_df, apps_df


def generate_transactions(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    time_bounds: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    disb_cfg = cfg["disbursement_reconciliation"]
    trx_cfg = cfg["transactions"]
    fraud_cfg = cfg["fraud_dgp"]

    start_sec = int(time_bounds["start_sec"])
    end_sec = int(time_bounds["end_sec"])
    num_days = int(time_bounds["num_days"])

    cust_lookup = customers_df.set_index("customer_id")
    is_fraud_map = cust_lookup["is_fraud_customer"].to_dict()
    prim_dev_map = cust_lookup["primary_device_id"].to_dict()
    prim_ip_map = cust_lookup["primary_ip_address"].to_dict()
    alt_dev_map = cust_lookup["alt_device_id"].to_dict()
    alt_ip_map = cust_lookup["alt_ip_address"].to_dict()
    income_map = cust_lookup["monthly_income"].to_dict()

    nf_fail_p = float(trx_cfg["non_fraud_fail_prob"])
    fr_fail_p = float(trx_cfg["fraud_fail_prob"])
    nf_intl_p = float(trx_cfg["non_fraud_intl_prob"])
    fr_intl_p = float(trx_cfg["fraud_intl_prob"])
    nf_alt_dev_p = float(trx_cfg["non_fraud_alt_device_prob"])
    fr_alt_dev_p = float(trx_cfg["fraud_alt_device_prob"])

    rows_app_id: list[str | None] = []
    rows_cid: list[str] = []
    rows_ts_sec: list[int] = []
    rows_type: list[str] = []
    rows_amt: list[float] = []
    rows_status: list[str] = []
    rows_intl: list[int] = []
    rows_dev: list[str] = []
    rows_ip: list[str] = []

    def append_trx(
        app_id: str | None,
        cid: str,
        ts_s: int,
        trx_type: str,
        amt: float,
        status: str,
        is_intl_override: int | None = None,
    ) -> None:
        fr = int(is_fraud_map[cid])
        if is_intl_override is None:
            intl_p = fr_intl_p if fr else nf_intl_p
            is_intl = int(rng.random() < intl_p)
        else:
            is_intl = is_intl_override
        alt_p = fr_alt_dev_p if fr else nf_alt_dev_p
        if rng.random() < alt_p:
            dev = str(alt_dev_map[cid])
            ip = str(alt_ip_map[cid])
        else:
            dev = str(prim_dev_map[cid])
            ip = str(prim_ip_map[cid])
        rows_app_id.append(app_id)
        rows_cid.append(cid)
        rows_ts_sec.append(min(max(ts_s, start_sec), end_sec))
        rows_type.append(trx_type)
        rows_amt.append(round(float(amt), 2))
        rows_status.append(status)
        rows_intl.append(is_intl)
        rows_dev.append(dev)
        rows_ip.append(ip)

    # 1. Disbursement reconciliation scenarios for Approved applications
    scen_dict = disb_cfg["scenario_probs"]
    scen_names = list(scen_dict.keys())
    scen_probs = np.array([float(scen_dict[k]) for k in scen_names], dtype=float)
    scen_probs /= scen_probs.sum()
    scenario_counts = {k: 0 for k in scen_names}

    under_lo, under_hi = map(float, disb_cfg["under_disb_ratio_range"])
    over_dup_p = float(disb_cfg["over_disb_duplicate_prob"])
    over_lo, over_hi = map(float, disb_cfg["over_disb_excess_ratio_range"])
    fail_two_p = float(disb_cfg["failed_only_two_attempts_prob"])

    approved_apps = apps_df[apps_df["loan_status"] == "Approved"]
    approved_disb_ts: dict[str, int] = {}
    drawn_scenarios = rng.choice(scen_names, size=len(approved_apps), p=scen_probs)

    for row, scen in zip(approved_apps.itertuples(index=False), drawn_scenarios):
        scenario_counts[str(scen)] += 1
        app_id = str(row.application_id)
        cid = str(row.customer_id)
        amt = float(row.loan_amount_requested)
        app_sec = int(row.apply_timestamp.value // 10**9)
        disb_sec = min(end_sec, app_sec + int(rng.integers(3600, 7 * 86400)))
        approved_disb_ts[cid] = min(approved_disb_ts.get(cid, end_sec), disb_sec)

        if scen == "reconciled":
            append_trx(app_id, cid, disb_sec, "Loan Disbursement", amt, "Success")
        elif scen == "reconciled_with_prior_failed_retry":
            retry_sec = min(end_sec, disb_sec + int(rng.integers(3600, 48 * 3600)))
            fail_sec = min(disb_sec, retry_sec)
            append_trx(app_id, cid, fail_sec, "Loan Disbursement", amt, "Failed")
            append_trx(app_id, cid, retry_sec, "Loan Disbursement", amt, "Success")
        elif scen == "unrecorded_pending":
            pass
        elif scen == "under_disbursement":
            ratio = float(rng.uniform(under_lo, under_hi))
            append_trx(app_id, cid, disb_sec, "Loan Disbursement", amt * ratio, "Success")
        elif scen == "over_disbursement":
            if rng.random() < over_dup_p:
                dup_sec = min(end_sec, disb_sec + int(rng.integers(60, 7200)))
                append_trx(app_id, cid, disb_sec, "Loan Disbursement", amt, "Success")
                append_trx(app_id, cid, dup_sec, "Loan Disbursement", amt, "Success")
            else:
                ratio = float(rng.uniform(over_lo, over_hi))
                append_trx(app_id, cid, disb_sec, "Loan Disbursement", amt * ratio, "Success")
        elif scen == "disbursement_failed_only":
            append_trx(app_id, cid, disb_sec, "Loan Disbursement", amt, "Failed")
            if rng.random() < fail_two_p:
                retry_sec = min(end_sec, disb_sec + int(rng.integers(3600, 72 * 3600)))
                append_trx(app_id, cid, retry_sec, "Loan Disbursement", amt, "Failed")

    # 2. Unauthorized & Orphan Failed Disbursements (customers with NO Approved loan)
    approved_cids = set(approved_apps["customer_id"].unique())
    declined_only_cids = np.array(
        [c for c in customers_df["customer_id"].tolist() if c not in approved_cids], dtype=object
    )
    n_unauth = int(disb_cfg["num_unauthorized_disbursements"])
    n_orphan_fail = int(disb_cfg["num_orphan_failed_disbursements"])
    assert len(declined_only_cids) >= n_unauth + n_orphan_fail, (
        f"Need >= {n_unauth + n_orphan_fail} declined-only customers, got {len(declined_only_cids)}"
    )

    unauth_w = float(fraud_cfg["unauthorized_disb_fraud_weight"])
    weights_declined = np.array([unauth_w if is_fraud_map[c] else 1.0 for c in declined_only_cids], dtype=float)
    weights_declined /= weights_declined.sum()
    unauth_cids = rng.choice(declined_only_cids, size=n_unauth, replace=False, p=weights_declined)
    unauth_set = set(unauth_cids.tolist())
    remaining_declined = np.array([c for c in declined_only_cids if c not in unauth_set], dtype=object)
    orphan_fail_cids = rng.choice(remaining_declined, size=n_orphan_fail, replace=False)

    orph_lo, orph_hi = map(float, disb_cfg["orphan_amount_range"])
    for cid in unauth_cids:
        ts_s = random_timestamp_in_window(rng, start_sec, num_days, 0.15, 4)
        append_trx(None, str(cid), ts_s, "Loan Disbursement", float(rng.uniform(orph_lo, orph_hi)), "Success")
    for cid in orphan_fail_cids:
        ts_s = random_timestamp_in_window(rng, start_sec, num_days, 0.15, 4)
        append_trx(None, str(cid), ts_s, "Loan Disbursement", float(rng.uniform(orph_lo, orph_hi)), "Failed")

    scenario_counts["unauthorized_disbursement"] = n_unauth
    scenario_counts["orphan_failed_disbursement"] = n_orphan_fail

    # 3. Normal account transactions per customer
    non_disb_min = int(trx_cfg["non_disb_min_per_customer"])
    non_disb_max = int(trx_cfg["non_disb_max_per_customer"])
    extra_emi_prob = float(trx_cfg["approved_extra_emi_prob"])
    type_dict = trx_cfg["type_weights"]
    type_names = list(type_dict.keys())
    type_probs = np.array([float(type_dict[t]) for t in type_names], dtype=float)
    type_probs /= type_probs.sum()

    for cid in customers_df["customer_id"].tolist():
        fr = int(is_fraud_map[cid])
        fail_p = fr_fail_p if fr else nf_fail_p
        inc = float(income_map[cid])
        n_trx = int(rng.integers(non_disb_min, non_disb_max + 1))
        drawn_types = rng.choice(type_names, size=n_trx, p=type_probs)

        for t_type in drawn_types:
            t_str = str(t_type)
            ts_s = random_timestamp_in_window(rng, start_sec, num_days, 0.08, 4)
            if t_str == "Deposit":
                amt = inc * float(rng.uniform(0.15, 1.15))
            elif t_str == "EMI Payment":
                amt = float(np.clip(inc * rng.uniform(0.08, 0.35), 75.0, 2200.0))
            elif t_str == "Bill Payment":
                amt = float(np.clip(inc * rng.uniform(0.02, 0.14), 15.0, 800.0))
            elif t_str == "Fund Transfer":
                amt = float(np.clip(inc * rng.uniform(0.05, 0.50), 25.0, 3500.0))
            else:  # Card Payment
                amt = float(np.clip(inc * rng.uniform(0.01, 0.22), 10.0, 1500.0))
            status = "Failed" if rng.random() < fail_p else "Success"
            append_trx(None, cid, ts_s, t_str, amt, status)

        if cid in approved_disb_ts and rng.random() < extra_emi_prob:
            base_s = approved_disb_ts[cid]
            emi_s = min(end_sec, base_s + int(rng.integers(15 * 86400, 45 * 86400)))
            amt = float(np.clip(inc * rng.uniform(0.10, 0.30), 80.0, 2000.0))
            status = "Failed" if rng.random() < fail_p else "Success"
            append_trx(None, cid, emi_s, "EMI Payment", amt, status)

    # 4. Intentionally unmapped COA type: Fee Adjustment (~150 rows)
    n_fees = int(trx_cfg["num_fee_adjustments"])
    fee_lo, fee_hi = map(float, trx_cfg["fee_adjustment_amount_range"])
    fee_cids = rng.choice(customers_df["customer_id"].to_numpy(), size=n_fees, replace=False)
    for cid in fee_cids:
        fr = int(is_fraud_map[str(cid)])
        fail_p = fr_fail_p if fr else nf_fail_p
        ts_s = random_timestamp_in_window(rng, start_sec, num_days, 0.05, 4)
        status = "Failed" if rng.random() < fail_p else "Success"
        append_trx(None, str(cid), ts_s, "Fee Adjustment", float(rng.uniform(fee_lo, fee_hi)), status)

    trx_df = pd.DataFrame(
        {
            "application_id": rows_app_id,
            "customer_id": rows_cid,
            "trx_timestamp": pd.to_datetime(rows_ts_sec, unit="s"),
            "transaction_type": rows_type,
            "transaction_amount": rows_amt,
            "transaction_status": rows_status,
            "is_international_transaction": rows_intl,
            "device_used": rows_dev,
            "ip_address": rows_ip,
        }
    )

    # Chronological balance simulation per customer
    trx_df["_is_inflow"] = trx_df["transaction_type"].isin(INFLOW_TYPES).astype(int)
    trx_df = trx_df.sort_values(
        ["customer_id", "trx_timestamp", "_is_inflow"],
        ascending=[True, True, False],
        kind="mergesort",
    ).reset_index(drop=True)

    cids_arr = trx_df["customer_id"].to_numpy()
    types_arr = trx_df["transaction_type"].to_numpy()
    amts_arr = trx_df["transaction_amount"].to_numpy()
    stats_arr = trx_df["transaction_status"].to_numpy()

    balances = np.empty(len(trx_df), dtype=float)
    opening_bal_map = {
        cid: float(income_map[cid]) * float(rng.uniform(0.5, 4.0))
        for cid in customers_df["customer_id"].tolist()
    }
    prev_cid = None
    bal = 0.0
    for idx in range(len(trx_df)):
        cid = cids_arr[idx]
        if cid != prev_cid:
            bal = opening_bal_map[cid]
            prev_cid = cid
        if stats_arr[idx] == "Success":
            if types_arr[idx] in INFLOW_TYPES:
                bal += float(amts_arr[idx])
            else:
                bal = max(0.0, bal - float(amts_arr[idx]))
        balances[idx] = round(bal, 2)
    trx_df["account_balance_after_transaction"] = balances
    trx_df = trx_df.drop(columns=["_is_inflow"])

    # Assign trx_fraud_flag for fraud customers whose modality includes trx
    trx_fraud_flag = np.zeros(len(trx_df), dtype=int)
    trx_eligible_cids = sorted(
        customers_df.loc[customers_df["fraud_modality"].isin(["trx_only", "both"]), "customer_id"].tolist()
    )
    max_frac = float(fraud_cfg["fraud_trx_flag_fraction_max"])
    trx_groups = trx_df.groupby("customer_id").indices
    for cid in trx_eligible_cids:
        idxs = trx_groups[cid]
        k_max = max(1, int(round(len(idxs) * max_frac)))
        k_flag = int(rng.integers(1, k_max + 1))
        # Slight non-deterministic weighting toward failed/intl rows so Failed rows carry both fraud & non-fraud
        row_w = np.where(stats_arr[idxs] == "Failed", 2.0, 1.0)
        row_w /= row_w.sum()
        chosen = rng.choice(idxs, size=k_flag, replace=False, p=row_w)
        trx_fraud_flag[chosen] = 1
    trx_df["trx_fraud_flag"] = trx_fraud_flag

    # Global chronological sort for clean TRX IDs
    trx_df = trx_df.sort_values(["trx_timestamp", "customer_id"], kind="mergesort").reset_index(drop=True)
    trx_df.insert(0, "transaction_id", [f"TRX-{i + 1:07d}" for i in range(len(trx_df))])

    return trx_df, scenario_counts


def run_audit_and_assertions(
    customers_df: pd.DataFrame,
    apps_df: pd.DataFrame,
    trx_df: pd.DataFrame,
    cust_signals: pd.DataFrame,
    scenario_counts: dict[str, int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    guard = cfg["anti_leakage_guardrails"]
    fraud_cfg = cfg["fraud_dgp"]

    # 1. Primary key & referential integrity
    assert apps_df["application_id"].is_unique, "Duplicate application_id detected"
    assert trx_df["transaction_id"].is_unique, "Duplicate transaction_id detected"
    assert len(apps_df) == int(cfg["population"]["num_applications"]), "Unexpected application count"
    assert customers_df["customer_id"].nunique() == int(cfg["population"]["num_customers"]), "Unexpected customer count"

    linked = trx_df[trx_df["application_id"].notna()][["application_id", "customer_id"]]
    app_owner = apps_df.set_index("application_id")["customer_id"]
    assert linked["application_id"].isin(app_owner.index).all(), "Orphan non-null application_id in transactions"
    assert (linked["application_id"].map(app_owner).to_numpy() == linked["customer_id"].to_numpy()).all(), (
        "application_id/customer_id mismatch in transactions"
    )

    # Date window check
    start_dt = pd.Timestamp(f"{cfg['population']['date_start']} 00:00:00")
    end_dt = pd.Timestamp(f"{cfg['population']['date_end']} 23:59:59")
    assert apps_df["apply_timestamp"].min() >= start_dt and apps_df["apply_timestamp"].max() <= end_dt
    assert trx_df["trx_timestamp"].min() >= start_dt and trx_df["trx_timestamp"].max() <= end_dt

    # Customer fraud label consistency
    app_fr = apps_df.groupby("customer_id")["app_fraud_flag"].max()
    trx_fr = trx_df.groupby("customer_id")["trx_fraud_flag"].max()
    audit_df = cust_signals.merge(
        customers_df[["customer_id", "is_fraud_customer"]], on="customer_id", how="inner"
    )
    audit_df["any_app_fraud"] = audit_df["customer_id"].map(app_fr).fillna(0).astype(int)
    audit_df["any_trx_fraud"] = audit_df["customer_id"].map(trx_fr).fillna(0).astype(int)
    derived_label = ((audit_df["any_app_fraud"] == 1) | (audit_df["any_trx_fraud"] == 1)).astype(int)
    assert (derived_label == audit_df["is_fraud_customer"]).all(), "Customer fraud label mismatch"

    # Fraud rate bounds
    cust_fraud_rate = float(audit_df["is_fraud_customer"].mean())
    lo_r, hi_r = map(float, fraud_cfg["target_rate_bounds"])
    assert lo_r <= cust_fraud_rate <= hi_r, f"Customer fraud rate {cust_fraud_rate:.4f} outside [{lo_r}, {hi_r}]"

    # Failed trx & declined app customer-level features
    failed_per_cust = trx_df[trx_df["transaction_status"] == "Failed"].groupby("customer_id").size()
    declined_per_cust = apps_df[apps_df["loan_status"] == "Declined"].groupby("customer_id").size()
    intl_per_cust = trx_df[trx_df["is_international_transaction"] == 1].groupby("customer_id").size()
    zero_bal_per_cust = trx_df[trx_df["account_balance_after_transaction"] <= 0.0].groupby("customer_id").size()
    fee_per_cust = trx_df[trx_df["transaction_type"] == "Fee Adjustment"].groupby("customer_id").size()

    audit_df["has_failed_trx"] = (audit_df["customer_id"].map(failed_per_cust).fillna(0) > 0).astype(int)
    audit_df["has_declined_app"] = (audit_df["customer_id"].map(declined_per_cust).fillna(0) > 0).astype(int)
    audit_df["has_intl_trx"] = (audit_df["customer_id"].map(intl_per_cust).fillna(0) > 0).astype(int)
    audit_df["has_zero_balance"] = (audit_df["customer_id"].map(zero_bal_per_cust).fillna(0) > 0).astype(int)
    audit_df["has_fee_adjustment"] = (audit_df["customer_id"].map(fee_per_cust).fillna(0) > 0).astype(int)

    fr_given_failed = float(audit_df.loc[audit_df["has_failed_trx"] == 1, "is_fraud_customer"].mean())
    fr_given_declined = float(audit_df.loc[audit_df["has_declined_app"] == 1, "is_fraud_customer"].mean())

    assert (
        float(guard["failed_trx_customer_fraud_rate_min"])
        <= fr_given_failed
        <= float(guard["failed_trx_customer_fraud_rate_max"])
    ), f"Fraud rate | failed_trx > 0 is {fr_given_failed:.4f}"
    assert fr_given_declined >= float(guard["declined_apps_customer_fraud_rate_min"]), (
        f"Fraud rate | declined_apps > 0 is {fr_given_declined:.4f}"
    )

    # Transaction-level failed rates by customer fraud status
    trx_with_cust_fr = trx_df.merge(
        customers_df[["customer_id", "is_fraud_customer"]], on="customer_id", how="left"
    )
    nf_fail_rate = float(
        (trx_with_cust_fr.loc[trx_with_cust_fr["is_fraud_customer"] == 0, "transaction_status"] == "Failed").mean()
    )
    fr_fail_rate = float(
        (trx_with_cust_fr.loc[trx_with_cust_fr["is_fraud_customer"] == 1, "transaction_status"] == "Failed").mean()
    )
    assert float(guard["non_fraud_trx_fail_rate_min"]) <= nf_fail_rate <= float(guard["non_fraud_trx_fail_rate_max"]), (
        f"Non-fraud trx failed rate {nf_fail_rate:.4f} out of bounds"
    )
    assert float(guard["fraud_trx_fail_rate_min"]) <= fr_fail_rate <= float(guard["fraud_trx_fail_rate_max"]), (
        f"Fraud trx failed rate {fr_fail_rate:.4f} out of bounds"
    )

    # Failed transactions and Declined applications must contain BOTH fraud and non-fraud rows
    failed_rows = trx_df[trx_df["transaction_status"] == "Failed"]
    assert (failed_rows["trx_fraud_flag"] == 0).any() and (failed_rows["trx_fraud_flag"] == 1).any(), (
        "Failed transactions must contain both trx_fraud_flag=0 and trx_fraud_flag=1"
    )
    declined_rows = apps_df[apps_df["loan_status"] == "Declined"]
    assert (declined_rows["app_fraud_flag"] == 0).any() and (declined_rows["app_fraud_flag"] == 1).any(), (
        "Declined applications must contain both app_fraud_flag=0 and app_fraud_flag=1"
    )

    # Single-feature purity check (no binary feature may yield 100% fraud purity)
    signal_cols = [
        "shared_device_cluster",
        "shared_ip_burst",
        "high_lti_spike",
        "low_credit_high_dti",
        "rapid_repeat_app",
        "late_night_app",
    ]
    all_check_cols = signal_cols + [
        "has_failed_trx",
        "has_declined_app",
        "has_intl_trx",
        "has_zero_balance",
        "has_fee_adjustment",
    ]
    purity_limit = float(guard["max_single_feature_purity_exclusive_limit"])
    max_purity = 0.0
    max_purity_col = ""
    for col in all_check_cols:
        sub = audit_df.loc[audit_df[col] == 1, "is_fraud_customer"]
        if len(sub) > 0:
            p = float(sub.mean())
            assert p < purity_limit, f"Deterministic leak: {col} has fraud purity {p:.4f}"
            if p > max_purity:
                max_purity = p
                max_purity_col = col

    # Fee Adjustment presence check
    fee_count = int((trx_df["transaction_type"] == "Fee Adjustment").sum())
    assert fee_count == int(cfg["transactions"]["num_fee_adjustments"]), f"Expected 150 Fee Adjustment rows, got {fee_count}"

    # Reconciliation scale summary
    total_approved_amt = float(apps_df.loc[apps_df["loan_status"] == "Approved", "loan_amount_requested"].sum())
    settled_disb_amt = float(
        trx_df.loc[
            (trx_df["transaction_type"] == "Loan Disbursement") & (trx_df["transaction_status"] == "Success"),
            "transaction_amount",
        ].sum()
    )
    failed_disb_amt = float(
        trx_df.loc[
            (trx_df["transaction_type"] == "Loan Disbursement") & (trx_df["transaction_status"] == "Failed"),
            "transaction_amount",
        ].sum()
    )
    scale_ratio = settled_disb_amt / total_approved_amt
    assert 0.90 <= scale_ratio <= 1.05, f"Unexpected settled/approved scale ratio: {scale_ratio:.4f}"

    # Univariate signal stats
    signal_stats: list[dict[str, Any]] = []
    for col in signal_cols:
        pos = audit_df.loc[audit_df[col] == 1, "is_fraud_customer"]
        neg = audit_df.loc[audit_df[col] == 0, "is_fraud_customer"]
        rate_pos = float(pos.mean()) if len(pos) else 0.0
        rate_neg = float(neg.mean()) if len(neg) else 0.0
        lift = rate_pos / cust_fraud_rate if cust_fraud_rate > 0 else 0.0
        corr = float(audit_df[col].corr(audit_df["is_fraud_customer"]))
        signal_stats.append(
            {
                "signal": col,
                "count_pos": int(len(pos)),
                "share_pct": 100.0 * len(pos) / len(audit_df),
                "fraud_rate_pos_pct": 100.0 * rate_pos,
                "fraud_rate_neg_pct": 100.0 * rate_neg,
                "lift": lift,
                "pearson_r": corr,
            }
        )

    unauth_rows = trx_df[
        (trx_df["transaction_type"] == "Loan Disbursement")
        & (trx_df["application_id"].isna())
        & (trx_df["transaction_status"] == "Success")
    ]
    orphan_fail_rows = trx_df[
        (trx_df["transaction_type"] == "Loan Disbursement")
        & (trx_df["application_id"].isna())
        & (trx_df["transaction_status"] == "Failed")
    ]

    approved_rate = float((apps_df["loan_status"] == "Approved").mean())
    declined_rate = float((apps_df["loan_status"] == "Declined").mean())

    return {
        "n_customers": len(customers_df),
        "n_apps": len(apps_df),
        "n_trx": len(trx_df),
        "n_fraud_customers": int(audit_df["is_fraud_customer"].sum()),
        "cust_fraud_rate": cust_fraud_rate,
        "approved_count": int((apps_df["loan_status"] == "Approved").sum()),
        "declined_count": int((apps_df["loan_status"] == "Declined").sum()),
        "approved_rate": approved_rate,
        "declined_rate": declined_rate,
        "total_approved_amt": total_approved_amt,
        "settled_disb_amt": settled_disb_amt,
        "failed_disb_amt": failed_disb_amt,
        "variance_amt": total_approved_amt - settled_disb_amt,
        "scale_ratio": scale_ratio,
        "scenario_counts": scenario_counts,
        "unauth_fraud_count": int(unauth_rows["customer_id"].map(is_fraud_map := customers_df.set_index("customer_id")["is_fraud_customer"].to_dict()).sum()),
        "orphan_fail_fraud_count": int(orphan_fail_rows["customer_id"].map(is_fraud_map).sum()),
        "fr_given_failed": fr_given_failed,
        "n_cust_failed": int(audit_df["has_failed_trx"].sum()),
        "n_cust_failed_fraud": int(audit_df.loc[audit_df["has_failed_trx"] == 1, "is_fraud_customer"].sum()),
        "fr_given_declined": fr_given_declined,
        "n_cust_declined": int(audit_df["has_declined_app"].sum()),
        "n_cust_declined_fraud": int(audit_df.loc[audit_df["has_declined_app"] == 1, "is_fraud_customer"].sum()),
        "nf_fail_rate": nf_fail_rate,
        "fr_fail_rate": fr_fail_rate,
        "max_purity": max_purity,
        "max_purity_col": max_purity_col,
        "signal_stats": signal_stats,
        "fee_count": fee_count,
        "failed_trx_flag_0": int((failed_rows["trx_fraud_flag"] == 0).sum()),
        "failed_trx_flag_1": int((failed_rows["trx_fraud_flag"] == 1).sum()),
        "declined_app_flag_0": int((declined_rows["app_fraud_flag"] == 0).sum()),
        "declined_app_flag_1": int((declined_rows["app_fraud_flag"] == 1).sum()),
        "apps_date_min": str(apps_df["apply_timestamp"].min()),
        "apps_date_max": str(apps_df["apply_timestamp"].max()),
        "trx_date_min": str(trx_df["trx_timestamp"].min()),
        "trx_date_max": str(trx_df["trx_timestamp"].max()),
        "trx_breakdown": (
            trx_df.assign(
                _cust_fraud=trx_df["customer_id"].map(is_fraud_map)
            )
            .groupby(["transaction_type", "transaction_status"], as_index=False)
            .agg(
                row_count=("transaction_id", "count"),
                total_amount=("transaction_amount", "sum"),
                trx_fraud_flagged=("trx_fraud_flag", "sum"),
                non_fraud_cust_rows=("_cust_fraud", lambda s: int((s == 0).sum())),
                fraud_cust_rows=("_cust_fraud", lambda s: int((s == 1).sum())),
            )
            .sort_values(["transaction_type", "transaction_status"])
        ),
    }


def write_audit_report(stats: dict[str, Any], cfg: dict[str, Any], out_path: Path) -> None:
    currency = cfg["currency"]
    seed = cfg["random_seed"]

    app_sc = stats["scenario_counts"]
    lines = [
        "# Synthetic Lending & Anti-Fraud Data Audit Profile (v2.0)",
        "",
        f"Generated deterministically by `src/01_generate_data.py` with `config/data_gen_config.yaml` (`random_seed={seed}`, `currency={currency}`).",
        "",
        "## 1. Dataset Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Unique Customers | {stats['n_customers']:,} |",
        f"| Loan Applications (`loan_applications.csv`) | {stats['n_apps']:,} |",
        f"| Approved Applications | {stats['approved_count']:,} ({stats['approved_rate'] * 100:.2f}%) |",
        f"| Declined Applications | {stats['declined_count']:,} ({stats['declined_rate'] * 100:.2f}%) |",
        f"| Transactions (`transactions.csv`) | {stats['n_trx']:,} |",
        f"| Fraud Customers (`is_fraud_customer = 1`) | {stats['n_fraud_customers']:,} ({stats['cust_fraud_rate'] * 100:.2f}%) |",
        f"| Applications Date Range | `{stats['apps_date_min']}` to `{stats['apps_date_max']}` |",
        f"| Transactions Date Range | `{stats['trx_date_min']}` to `{stats['trx_date_max']}` |",
        "| Duplicate Primary Keys (`application_id`, `transaction_id`) | 0 (Verified) |",
        "| Non-null `application_id` FK Integrity | 100% matched with matching `customer_id` (Verified) |",
        "",
        "## 2. Scale & Reconciliation Preview",
        "",
        "Comparing approved loan principal against settled `Loan Disbursement` volume (resolving v1.0's 834x unlinked table mismatch):",
        "",
        "| Metric | Amount (USD) / Ratio |",
        "| :--- | ---: |",
        f"| Total Approved Loan Amount | ${stats['total_approved_amt']:,.2f} |",
        f"| Total Settled Disbursement Amount (`Success`) | ${stats['settled_disb_amt']:,.2f} |",
        f"| Total Failed Disbursement Attempt Amount (`Failed`) | ${stats['failed_disb_amt']:,.2f} |",
        f"| Net Principal Variance (Approved − Settled) | ${stats['variance_amt']:,.2f} |",
        f"| Settled / Approved Ratio | {stats['scale_ratio']:.4f}x |",
        "",
        "### Disbursement Scenario Distribution",
        "",
        "| Scenario | Count | Share of Approved (%) | Notes |",
        "| :--- | ---: | ---: | :--- |",
        f"| Reconciled | {app_sc['reconciled']:,} | {100.0 * app_sc['reconciled'] / stats['approved_count']:.2f}% | 1 `Success` matching approved amount |",
        f"| Reconciled with Prior Failed Retry | {app_sc['reconciled_with_prior_failed_retry']:,} | {100.0 * app_sc['reconciled_with_prior_failed_retry'] / stats['approved_count']:.2f}% | 1 `Failed` + 1 `Success` matching approved amount |",
        f"| Unrecorded / Pending Disbursement | {app_sc['unrecorded_pending']:,} | {100.0 * app_sc['unrecorded_pending'] / stats['approved_count']:.2f}% | Approved, 0 disbursement rows |",
        f"| Under-Disbursement | {app_sc['under_disbursement']:,} | {100.0 * app_sc['under_disbursement'] / stats['approved_count']:.2f}% | `Success` = 70%–95% of approved amount |",
        f"| Over-Disbursement | {app_sc['over_disbursement']:,} | {100.0 * app_sc['over_disbursement'] / stats['approved_count']:.2f}% | Duplicate or 105%–130% excess disbursement |",
        f"| Disbursement Failed Only | {app_sc['disbursement_failed_only']:,} | {100.0 * app_sc['disbursement_failed_only'] / stats['approved_count']:.2f}% | 1–2 `Failed` rows, 0 `Success` |",
        f"| Unauthorized Disbursement (No Approved Loan) | {app_sc['unauthorized_disbursement']:,} | — | `NULL` `application_id`, `Success` ({stats['unauth_fraud_count']} fraud / {app_sc['unauthorized_disbursement'] - stats['unauth_fraud_count']} non-fraud) |",
        f"| Orphan Failed Disbursement (No Approved Loan) | {app_sc['orphan_failed_disbursement']:,} | — | `NULL` `application_id`, `Failed` ({stats['orphan_fail_fraud_count']} fraud / {app_sc['orphan_failed_disbursement'] - stats['orphan_fail_fraud_count']} non-fraud) |",
        "",
        "## 3. Anti-Leakage Verification",
        "",
        "| Check | Empirical Value | Guardrail | Status |",
        "| :--- | ---: | :--- | :--- |",
        f"| Overall Customer Fraud Rate | {stats['cust_fraud_rate'] * 100:.2f}% | 3.00%–3.50% | PASS |",
        f"| Customer Fraud Rate given `failed_trx > 0` | {stats['fr_given_failed'] * 100:.2f}% ({stats['n_cust_failed_fraud']:,} / {stats['n_cust_failed']:,}) | 10.00%–55.00% (never 100%) | PASS |",
        f"| Customer Fraud Rate given `declined_apps > 0` | {stats['fr_given_declined'] * 100:.2f}% ({stats['n_cust_declined_fraud']:,} / {stats['n_cust_declined']:,}) | > 0.00% (never 0%) | PASS |",
        f"| Transaction `Failed` Rate (Non-Fraud Customers) | {stats['nf_fail_rate'] * 100:.2f}% | 1.50%–3.50% | PASS |",
        f"| Transaction `Failed` Rate (Fraud Customers) | {stats['fr_fail_rate'] * 100:.2f}% | 15.00%–25.00% | PASS |",
        f"| `Failed` Rows (`trx_fraud_flag` 0 / 1) | {stats['failed_trx_flag_0']:,} / {stats['failed_trx_flag_1']:,} | Both > 0 | PASS |",
        f"| `Declined` Apps (`app_fraud_flag` 0 / 1) | {stats['declined_app_flag_0']:,} / {stats['declined_app_flag_1']:,} | Both > 0 | PASS |",
        f"| Max Single Binary Feature Fraud Purity | {stats['max_purity'] * 100:.2f}% (`{stats['max_purity_col']}`) | < 100.00% | PASS |",
        "",
        "### Pre-Decision Behavioral & Credit Signal Lift",
        "",
        "| Pre-Decision Signal | Customers Flagged | Population Share | Fraud Rate (Signal=1) | Fraud Rate (Signal=0) | Lift vs Baseline | Pearson r |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in stats["signal_stats"]:
        lines.append(
            f"| `{s['signal']}` | {s['count_pos']:,} | {s['share_pct']:.2f}% | "
            f"{s['fraud_rate_pos_pct']:.2f}% | {s['fraud_rate_neg_pct']:.2f}% | "
            f"{s['lift']:.2f}x | {s['pearson_r']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Transaction Type & Status Breakdown",
            "",
            f"Confirms `{stats['fee_count']:,}` `Fee Adjustment` rows exist for intentionally unmapped COA exception testing, and `Failed` rows span both fraud and non-fraud accounts.",
            "",
            "| Transaction Type | Status | Rows | Total Amount (USD) | `trx_fraud_flag = 1` | Non-Fraud Cust Rows | Fraud Cust Rows |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in stats["trx_breakdown"].itertuples(index=False):
        lines.append(
            f"| {r.transaction_type} | {r.transaction_status} | {r.row_count:,} | "
            f"${r.total_amount:,.2f} | {r.trx_fraud_flagged:,} | "
            f"{r.non_fraud_cust_rows:,} | {r.fraud_cust_rows:,} |"
        )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    rng = np.random.default_rng(int(cfg["random_seed"]))

    customers_df, apps_df, time_bounds = generate_customers_and_applications(rng, cfg)
    cust_signals = compute_pre_decision_signals(apps_df, customers_df, cfg["fraud_dgp"])
    customers_df, apps_df = assign_fraud_and_decisions(rng, customers_df, apps_df, cust_signals, cfg)
    trx_df, scenario_counts = generate_transactions(rng, customers_df, apps_df, time_bounds, cfg)

    stats = run_audit_and_assertions(customers_df, apps_df, trx_df, cust_signals, scenario_counts, cfg)

    # Save raw CSVs with exact requested column schemas
    app_cols = [
        "application_id",
        "customer_id",
        "apply_timestamp",
        "loan_amount_requested",
        "monthly_income",
        "credit_score",
        "debt_to_income_ratio",
        "device_id",
        "ip_address",
        "loan_status",
        "app_fraud_flag",
    ]
    trx_cols = [
        "transaction_id",
        "application_id",
        "customer_id",
        "trx_timestamp",
        "transaction_type",
        "transaction_amount",
        "transaction_status",
        "is_international_transaction",
        "device_used",
        "ip_address",
        "account_balance_after_transaction",
        "trx_fraud_flag",
    ]

    apps_out = REPO_ROOT / cfg["outputs"]["loan_applications_path"]
    trx_out = REPO_ROOT / cfg["outputs"]["transactions_path"]
    audit_out = REPO_ROOT / cfg["outputs"]["audit_profile_path"]

    apps_out.parent.mkdir(parents=True, exist_ok=True)
    trx_out.parent.mkdir(parents=True, exist_ok=True)

    apps_df[app_cols].to_csv(apps_out, index=False)
    trx_df[trx_cols].to_csv(trx_out, index=False)
    write_audit_report(stats, cfg, audit_out)

    print("=== Milestone 1 Data Generation Complete (seed={}) ===".format(cfg["random_seed"]))
    print(f"Customers:          {stats['n_customers']:,}")
    print(f"Applications:       {stats['n_apps']:,} (Approved: {stats['approved_rate']*100:.2f}%, Declined: {stats['declined_rate']*100:.2f}%)")
    print(f"Transactions:       {stats['n_trx']:,} (Fee Adjustment: {stats['fee_count']:,})")
    print(f"Approved Amount:    ${stats['total_approved_amt']:,.2f}")
    print(f"Settled Disb Amt:   ${stats['settled_disb_amt']:,.2f} (Ratio: {stats['scale_ratio']:.4f}x)")
    print(f"Customer Fraud:     {stats['n_fraud_customers']:,} ({stats['cust_fraud_rate']*100:.2f}%)")
    print(f"Fraud | FailedTrx:  {stats['fr_given_failed']*100:.2f}% ({stats['n_cust_failed_fraud']:,}/{stats['n_cust_failed']:,})")
    print(f"Fraud | Declined:   {stats['fr_given_declined']*100:.2f}% ({stats['n_cust_declined_fraud']:,}/{stats['n_cust_declined']:,})")
    print(f"Trx Fail Rate NF/F: {stats['nf_fail_rate']*100:.2f}% / {stats['fr_fail_rate']*100:.2f}%")
    print(f"Max Feature Purity: {stats['max_purity']*100:.2f}% ({stats['max_purity_col']})")
    print("ALL ASSERTIONS PASSED.")
    print(f"Wrote: {apps_out}")
    print(f"Wrote: {trx_out}")
    print(f"Wrote: {audit_out}")


if __name__ == "__main__":
    main()
