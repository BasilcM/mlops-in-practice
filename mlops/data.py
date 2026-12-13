"""Data: a churn dataset that changes over time, plus validation and fingerprinting.

The generator simulates monthly batches of customers. From `drift_start`
onwards the world changes the way real worlds do:
  - prices go up                         (data drift: monthly_charges shifts)
  - customers become more price-sensitive (concept drift: same inputs, new outcome)
  - a new payment method appears          (category drift: a value training never saw)
That gives the monitoring part of the series something real to detect.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_charges", "support_calls", "usage_gb", "contract", "payment_method", "region"]
NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "usage_gb"]
CATEGORICAL = ["contract", "payment_method", "region"]
TARGET = "churned"


def generate_month(month: int, n: int = 5000, drift_start: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed * 1000 + month)
    drifted = month >= drift_start
    k = max(0, month - drift_start + 1)  # drift grows month by month

    contract = rng.choice(["monthly", "one_year", "two_year"], n, p=[0.55, 0.25, 0.20])
    tenure = np.clip(rng.gamma(2.0, 12.0, n), 0, 120).round()
    price_bump = 1.0 + (0.03 * k if drifted else 0.0)
    charges = np.clip(rng.normal(55, 18, n) * price_bump, 10, 250).round(2)
    support = rng.poisson(1.2 + (0.12 * k if drifted else 0.0), n)
    usage = np.clip(rng.lognormal(3.0, 0.6, n), 0, 500).round(1)
    methods, p = ["card", "bank", "upi"], [0.45, 0.25, 0.30]
    if month >= drift_start + 1:
        methods, p = ["card", "bank", "upi", "wallet"], [0.35, 0.20, 0.25, 0.20]
    payment = rng.choice(methods, n, p=p)
    region = rng.choice(["north", "south", "east", "west"], n)

    price_sensitivity = 0.035 + (0.006 * k if drifted else 0.0)  # concept drift
    logit = (-1.2
             + price_sensitivity * (charges - 55)
             + 0.45 * support
             - 0.035 * tenure
             + np.select([contract == "monthly", contract == "one_year"], [1.1, 0.0], -1.0)
             + 0.5 * (payment == "wallet")
             - 0.004 * (usage - 20))
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({"month": month, "customer_id": [f"m{month}-{i}" for i in range(n)],
                         "tenure_months": tenure, "monthly_charges": charges, "support_calls": support,
                         "usage_gb": usage, "contract": contract, "payment_method": payment, "region": region,
                         TARGET: churned.astype(int)})


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash of a dataset: same data -> same id, any change -> new id."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df.sort_index(axis=1), index=False).values.tobytes())
    return h.hexdigest()[:16]


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


SCHEMA = {
    "tenure_months": (0, 150), "monthly_charges": (0, 400), "support_calls": (0, 50), "usage_gb": (0, 2000),
}
KNOWN = {"contract": {"monthly", "one_year", "two_year"}, "payment_method": {"card", "bank", "upi"},
         "region": {"north", "south", "east", "west"}}


def validate(df: pd.DataFrame, require_target: bool = True, max_null_frac: float = 0.01,
             min_rows: int = 500) -> ValidationReport:
    """Hard errors stop the pipeline; warnings are logged and monitored."""
    errs, warns = [], []
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return ValidationReport(False, [f"missing columns: {missing}"])
    if len(df) < min_rows:
        errs.append(f"too few rows: {len(df)}")
    for col, (lo, hi) in SCHEMA.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            errs.append(f"{col} is not numeric")
            continue
        nulls = df[col].isna().mean()
        if nulls > max_null_frac:
            errs.append(f"{col}: {nulls:.1%} nulls")
        bad = ((df[col] < lo) | (df[col] > hi)).mean()
        if bad > 0:
            errs.append(f"{col}: {bad:.1%} outside [{lo}, {hi}]")
    for col, allowed in KNOWN.items():
        unseen = set(df[col].dropna().unique()) - allowed
        if unseen:
            share = df[col].isin(unseen).mean()
            warns.append(f"{col}: unseen values {sorted(unseen)} ({share:.1%} of rows)")
    if require_target:
        rate = df[TARGET].mean()
        if not 0.02 <= rate <= 0.8:
            errs.append(f"implausible churn rate {rate:.1%}")
    return ValidationReport(not errs, errs, warns)
