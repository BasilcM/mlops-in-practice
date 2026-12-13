"""Model serving: loads the champion by alias, logs every prediction, shadows the challenger.

The prediction log is what monitoring reads. Without it you can't compute
drift, join late-arriving labels, or explain a single decision later.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlops.data import FEATURES, validate
from mlops.registry import load, version_of

LOG_DB = os.environ.get("PREDICTION_LOG", "predictions.db")
state: dict = {}
lock = threading.Lock()


def _db():
    con = sqlite3.connect(LOG_DB, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        ts REAL, customer_id TEXT, features TEXT, score REAL, model_version TEXT,
        shadow_score REAL, shadow_version TEXT)""")
    return con


def load_models():
    with lock:
        state["champion"], state["champion_v"] = load("champion"), version_of("champion")
        v = version_of("challenger")
        state["challenger"], state["challenger_v"] = (load("challenger"), v) if v else (None, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["db"] = _db()
    load_models()
    yield
    state["db"].close()


app = FastAPI(title="churn model", lifespan=lifespan)


class Customer(BaseModel):
    customer_id: str
    tenure_months: float = Field(ge=0, le=150)
    monthly_charges: float = Field(ge=0, le=400)
    support_calls: int = Field(ge=0, le=50)
    usage_gb: float = Field(ge=0, le=2000)
    contract: str
    payment_method: str
    region: str


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@app.get("/healthz")
def healthz():
    return {"ok": True, "champion": state.get("champion_v"), "challenger": state.get("challenger_v")}


@app.post("/predict")
def predict(batch: Batch):
    df = pd.DataFrame([c.model_dump() for c in batch.customers])
    report = validate(df, require_target=False, max_null_frac=0.0, min_rows=1)
    if not report.ok:
        raise HTTPException(422, report.errors)
    with lock:
        champ, cv, chall, xv = state["champion"], state["champion_v"], state["challenger"], state["challenger_v"]
    scores = champ.predict_proba(df[FEATURES])[:, 1]
    # Shadow mode: score with the challenger too, log it, never return it.
    shadow = chall.predict_proba(df[FEATURES])[:, 1] if chall is not None else [None] * len(df)
    now = time.time()
    state["db"].executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?,?)", [
        (now, r["customer_id"], json.dumps({f: r[f] for f in FEATURES}, default=str), float(s), cv,
         None if sh is None else float(sh), xv)
        for r, s, sh in zip(df.to_dict("records"), scores, shadow)])
    state["db"].commit()
    return {"model_version": cv, "warnings": report.warnings,
            "predictions": [{"customer_id": c.customer_id, "churn_probability": round(float(s), 4)}
                            for c, s in zip(batch.customers, scores)]}


@app.post("/admin/reload")
def reload():
    """Call after promotion or rollback; serving follows the registry aliases."""
    load_models()
    return {"champion": state["champion_v"], "challenger": state["challenger_v"]}
