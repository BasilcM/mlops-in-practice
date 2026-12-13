"""Monitoring: input drift (PSI), prediction drift, and performance once labels arrive.

PSI (Population Stability Index) compares the distribution of a feature in
production with the training reference, bucket by bucket:
    PSI = sum((prod% - ref%) * ln(prod% / ref%))
Common rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import CATEGORICAL, NUMERIC, TARGET

EPS = 1e-4


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = set(ref.unique()) | set(cur.unique())
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    return float(((c - r) * np.log(c / r)).sum())


@dataclass
class DriftReport:
    feature_psi: dict[str, float]
    prediction_psi: float
    auc: float | None
    status: str                         # ok | warn | retrain
    reasons: list[str] = field(default_factory=list)
    calibration_gap: float | None = None  # mean predicted - observed rate


def check(reference: pd.DataFrame, current: pd.DataFrame, ref_scores: np.ndarray, cur_scores: np.ndarray,
          baseline_auc: float | None = None, warn_psi: float = 0.1, alert_psi: float = 0.25,
          max_auc_drop: float = 0.03, max_calibration_gap: float = 0.05) -> DriftReport:
    psi = {c: psi_numeric(reference[c], current[c]) for c in NUMERIC}
    psi |= {c: psi_categorical(reference[c], current[c]) for c in CATEGORICAL}
    pred_psi = psi_numeric(pd.Series(ref_scores), pd.Series(cur_scores))
    auc = gap = None
    if TARGET in current and current[TARGET].nunique() == 2:  # labels have arrived for this window
        auc = float(roc_auc_score(current[TARGET], cur_scores))
        gap = float(np.mean(cur_scores) - current[TARGET].mean())

    reasons, status = [], "ok"
    major = [f"{k} PSI {v:.2f}" for k, v in psi.items() if v >= alert_psi]
    moderate = [f"{k} PSI {v:.2f}" for k, v in psi.items() if warn_psi <= v < alert_psi]
    if moderate or pred_psi >= warn_psi:
        status = "warn"
        reasons += moderate + ([f"prediction PSI {pred_psi:.2f}"] if pred_psi >= warn_psi else [])
    if major:
        status = "retrain"
        reasons += major
    if auc is not None and baseline_auc is not None and auc < baseline_auc - max_auc_drop:
        status = "retrain"
        reasons.append(f"AUC {auc:.3f} dropped >{max_auc_drop} below {baseline_auc:.3f}")
    # Ranking can stay good while probabilities go wrong. If decisions use the
    # probability (thresholds, expected cost), calibration is a first-class alert.
    if gap is not None and abs(gap) > max_calibration_gap:
        status = "retrain"
        reasons.append(f"calibration off by {gap:+.3f} (predicted vs observed rate)")
    return DriftReport(psi, pred_psi, auc, status, reasons, gap)
