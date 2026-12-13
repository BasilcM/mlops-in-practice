"""Reproducible training: validate -> train -> evaluate -> log -> register.

Everything needed to reproduce a model is recorded on the MLflow run:
data fingerprint, code version, parameters, seed, metrics, slice metrics,
and the model itself with its input signature.
"""
from __future__ import annotations

import os
import subprocess

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET, fingerprint, validate

MODEL_NAME = os.environ.get("MODEL_NAME", "churn")

# MLflow 3 saves scikit-learn models with skops instead of pickle, so loading a model
# can't execute arbitrary code. skops refuses any type you haven't explicitly trusted.
# These are the scikit-learn internals a HistGradientBoosting pipeline needs; review
# this list whenever you change the model class.
SKOPS_TRUSTED = [
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_SHA", "unknown")


def build_model(params: dict) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    clf = HistGradientBoostingClassifier(
        max_iter=params["max_iter"], learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
        categorical_features=[0, 1, 2], random_state=params["seed"])
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(model, df: pd.DataFrame) -> dict:
    p = model.predict_proba(df[FEATURES])[:, 1]
    y = df[TARGET].values
    out = {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
           "positive_rate": float(y.mean()), "n": len(df)}
    for contract, g in df.assign(_p=p).groupby("contract"):  # slice metrics: averages hide failures
        if g[TARGET].nunique() == 2:
            out[f"auc_contract_{contract}"] = roc_auc_score(g[TARGET], g["_p"])
    return {k: float(v) for k, v in out.items()}


def train(train_df: pd.DataFrame, eval_df: pd.DataFrame, params: dict | None = None, register: bool = True,
          alias: str = "challenger", tags: dict | None = None) -> dict:
    params = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "seed": 42, **(params or {})}
    report = validate(train_df)
    if not report.ok:
        raise ValueError(f"training data failed validation: {report.errors}")

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run() as run:
        np.random.seed(params["seed"])
        model = build_model(params).fit(train_df[FEATURES], train_df[TARGET])
        metrics = evaluate(model, eval_df)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"data.train_fingerprint": fingerprint(train_df), "data.eval_fingerprint": fingerprint(eval_df),
                         "data.train_months": ",".join(map(str, sorted(train_df["month"].unique()))),
                         "data.rows": str(len(train_df)), "code.git_sha": git_sha(),
                         "validation.warnings": "; ".join(report.warnings) or "none", **(tags or {})})
        # Reference statistics for drift monitoring travel with the model.
        ref = train_df[FEATURES].copy()
        mlflow.log_table(ref.sample(min(len(ref), 5000), random_state=0), "reference_sample.json")

        sig = infer_signature(train_df[FEATURES].head(50).astype({c: "float64" for c in NUMERIC}), model.predict_proba(train_df[FEATURES].head(50))[:, 1])
        info = mlflow.sklearn.log_model(model, name="model", signature=sig, input_example=train_df[FEATURES].head(3),
                                        registered_model_name=MODEL_NAME if register else None,
                                        skops_trusted_types=SKOPS_TRUSTED)
        version = None
        if register:
            client = mlflow.MlflowClient()
            version = str(info.registered_model_version)
            client.set_registered_model_alias(MODEL_NAME, alias, version)
        return {"run_id": run.info.run_id, "version": version, "metrics": metrics, "model": model}
