import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from mlops import monitor, registry  # noqa: E402
from mlops.data import FEATURES, fingerprint, generate_month, validate  # noqa: E402
from mlops.train import train  # noqa: E402

FAST = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 15, "seed": 1}


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "pred.db"))
    yield tmp_path


# ---------------------------------------------------------------- data
def test_generator_is_deterministic_and_fingerprint_detects_change():
    a, b = generate_month(1, n=1000), generate_month(1, n=1000)
    assert fingerprint(a) == fingerprint(b)
    b.loc[0, "monthly_charges"] += 1
    assert fingerprint(a) != fingerprint(b)


def test_validation_catches_bad_data_and_warns_on_new_categories():
    df = generate_month(0, n=1000)
    assert validate(df).ok
    bad = df.copy()
    bad.loc[:50, "monthly_charges"] = -5
    r = validate(bad)
    assert not r.ok and "monthly_charges" in r.errors[0]
    drifted = generate_month(8, n=1000, drift_start=3)
    r = validate(drifted)
    assert r.ok and any("wallet" in w for w in r.warnings)
    assert not validate(df.drop(columns=["region"])).ok


# ---------------------------------------------------------------- monitoring
def test_psi_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 20000))
    assert monitor.psi_numeric(ref, pd.Series(rng.normal(0, 1, 20000))) < 0.01
    assert monitor.psi_numeric(ref, pd.Series(rng.normal(1, 1, 20000))) > 0.25
    cat_ref = pd.Series(["a"] * 500 + ["b"] * 500)
    assert monitor.psi_categorical(cat_ref, pd.Series(["a"] * 300 + ["b"] * 300 + ["c"] * 400)) > 0.25


def test_monitor_flags_drift_and_calibration():
    ref, cur = generate_month(0, n=3000), generate_month(9, n=3000, drift_start=3)
    scores_ref = np.full(len(ref), ref["churned"].mean())
    rep = monitor.check(ref[FEATURES], cur, scores_ref, np.full(len(cur), ref["churned"].mean()))
    assert rep.status == "retrain"
    assert any("payment_method" in r for r in rep.reasons)
    assert any("calibration" in r for r in rep.reasons)
    same = monitor.check(ref[FEATURES], generate_month(1, n=3000), scores_ref, scores_ref)
    assert same.status == "ok"


# ---------------------------------------------------------------- registry lifecycle
def test_train_gate_promote_rollback(tracking):
    tr, hold = generate_month(0, n=3000), generate_month(1, n=2000)
    first = train(tr, hold, FAST)
    assert first["metrics"]["auc"] > 0.7 and first["version"] == "1"
    g = registry.gate(hold)
    assert g.passed, g.reasons
    assert registry.promote() == "1" and registry.version_of("challenger") is None

    # A deliberately bad challenger (trained on shuffled labels) must be blocked by the gate.
    shuffled = tr.assign(churned=np.random.default_rng(0).permutation(tr["churned"].values))
    train(shuffled, hold, FAST)
    bad = registry.gate(hold)
    assert not bad.passed and any("floor" in r or "worse" in r for r in bad.reasons)

    good = train(pd.concat([tr, hold]), generate_month(2, n=2000), FAST)
    assert registry.gate(generate_month(2, n=2000)).passed
    assert registry.promote() == good["version"]
    assert registry.rollback() == "1" and registry.version_of("champion") == "1"

    run = mlflow.get_run(first["run_id"])
    assert run.data.tags["data.train_fingerprint"] == fingerprint(tr)


# ---------------------------------------------------------------- serving
def test_serving_predicts_logs_and_shadows(tracking):
    import sqlite3

    from fastapi.testclient import TestClient

    tr, hold = generate_month(0, n=3000), generate_month(1, n=2000)
    train(tr, hold, FAST)
    registry.promote()
    train(pd.concat([tr, hold]), hold, FAST)  # stays as challenger -> shadow

    from serve import app as serving

    serving.LOG_DB = os.environ["PREDICTION_LOG"]
    rows = generate_month(2, n=5)[FEATURES + ["customer_id"]].to_dict("records")
    with TestClient(serving.app) as c:
        assert c.get("/healthz").json()["challenger"] == "2"
        r = c.post("/predict", json={"customers": rows})
        assert r.status_code == 200 and r.json()["model_version"] == "1"
        assert len(r.json()["predictions"]) == 5
        bad = dict(rows[0], monthly_charges=-1)
        assert c.post("/predict", json={"customers": [bad]}).status_code == 422
    con = sqlite3.connect(serving.LOG_DB)
    logged = con.execute("SELECT count(*), count(shadow_score), min(shadow_version) FROM predictions").fetchone()
    assert logged == (5, 5, "2")
