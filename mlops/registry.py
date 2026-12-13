"""Registry operations: quality gates, promotion and rollback with MLflow aliases.

Aliases are the deployment contract. Serving always loads models:/churn@champion,
so promoting or rolling back is moving a pointer, not shipping code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mlflow
import pandas as pd

from .train import MODEL_NAME, evaluate


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    challenger: dict = field(default_factory=dict)
    champion: dict = field(default_factory=dict)


def load(alias: str):
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")


def version_of(alias: str) -> str | None:
    try:
        return str(mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, alias).version)
    except Exception:
        return None


def gate(holdout: pd.DataFrame, min_auc: float = 0.70, max_regression: float = 0.005,
         max_slice_regression: float = 0.02, max_brier: float = 0.25) -> GateResult:
    """Challenger must clear absolute floors AND not be worse than the champion on the same fresh data."""
    ch = evaluate(load("challenger"), holdout)
    reasons = []
    if ch["auc"] < min_auc:
        reasons.append(f"AUC {ch['auc']:.3f} below floor {min_auc}")
    if ch["brier"] > max_brier:
        reasons.append(f"Brier {ch['brier']:.3f} above ceiling {max_brier}")
    champ = {}
    if version_of("champion"):
        champ = evaluate(load("champion"), holdout)
        if ch["auc"] < champ["auc"] - max_regression:
            reasons.append(f"AUC {ch['auc']:.3f} worse than champion {champ['auc']:.3f}")
        for k in (k for k in ch if k.startswith("auc_contract_")):
            if k in champ and ch[k] < champ[k] - max_slice_regression:
                reasons.append(f"{k} {ch[k]:.3f} regressed vs champion {champ[k]:.3f}")
    return GateResult(not reasons, reasons, ch, champ)


def promote() -> str:
    """challenger -> champion; old champion kept as 'previous' for one-step rollback."""
    client = mlflow.MlflowClient()
    new = version_of("challenger")
    old = version_of("champion")
    if old:
        client.set_registered_model_alias(MODEL_NAME, "previous", old)
    client.set_registered_model_alias(MODEL_NAME, "champion", new)
    client.delete_registered_model_alias(MODEL_NAME, "challenger")
    return new


def rollback() -> str:
    client = mlflow.MlflowClient()
    prev = version_of("previous")
    if not prev:
        raise RuntimeError("no previous version to roll back to")
    client.set_registered_model_alias(MODEL_NAME, "champion", prev)
    return prev
