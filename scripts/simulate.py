"""Simulate a year in production and compare three operating strategies.

  never      train once, never retrain
  scheduled  retrain every month on the latest labelled data, promote blindly
  triggered  monitor drift + AUC; retrain only when monitoring says so,
             and promote only if the challenger passes the quality gate

python scripts/simulate.py --months 12 --out results/simulation.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from mlops import monitor, registry  # noqa: E402
from mlops.data import FEATURES, TARGET, generate_month  # noqa: E402
from mlops.train import build_model, evaluate, train  # noqa: E402

PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "seed": 42}


def main(a):
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        tmp = tempfile.mkdtemp()
        mlflow.set_tracking_uri(f"sqlite:///{tmp}/mlflow.db")
    months = {m: generate_month(m, n=a.rows, drift_start=a.drift_start) for m in range(a.months + 2)}

    # Month 0-1: initial training; month 2 onwards: production.
    init_train = pd.concat([months[0], months[1]])
    holdout = months[1].sample(frac=0.3, random_state=0)
    t0 = time.perf_counter()
    first = train(pd.concat([months[0], months[1].drop(holdout.index)]), holdout, PARAMS, alias="challenger",
                  tags={"strategy": "triggered", "reason": "initial"})
    g = registry.gate(holdout)
    assert g.passed, g.reasons
    registry.promote()
    reference = init_train[FEATURES]
    ref_scores = first["model"].predict_proba(reference)[:, 1]
    baseline_auc = first["metrics"]["auc"]

    never = first["model"]
    scheduled = first["model"]
    rows, retrains = [], {"scheduled": 0, "triggered": 0}
    trig_ref, trig_ref_scores, trig_baseline = reference, ref_scores, baseline_auc

    for m in range(2, a.months + 2):
        cur = months[m]
        champion = registry.load("champion")
        auc = {"never": evaluate(never, cur)["auc"], "scheduled": evaluate(scheduled, cur)["auc"],
               "triggered": evaluate(champion, cur)["auc"]}
        actual = float(cur[TARGET].mean())
        pred_rate = {"never": float(never.predict_proba(cur[FEATURES])[:, 1].mean()),
                     "triggered": float(champion.predict_proba(cur[FEATURES])[:, 1].mean())}
        rep = monitor.check(trig_ref, cur, trig_ref_scores, champion.predict_proba(cur[FEATURES])[:, 1],
                            baseline_auc=trig_baseline)
        action = "none"

        # scheduled: retrain on last two labelled months, every month, no gate
        scheduled = build_model(PARAMS).fit(pd.concat([months[m - 1], cur])[FEATURES], pd.concat([months[m - 1], cur])[TARGET])
        retrains["scheduled"] += 1

        # triggered: retrain only when monitoring says so; promote only through the gate
        if rep.status == "retrain":
            hold = cur.sample(frac=0.3, random_state=m)
            tr = pd.concat([months[m - 1], cur.drop(hold.index)])
            res = train(tr, hold, PARAMS, alias="challenger", tags={"strategy": "triggered", "reason": "; ".join(rep.reasons)[:250]})
            g = registry.gate(hold)
            if g.passed:
                v = registry.promote()
                retrains["triggered"] += 1
                action = f"retrained -> v{v} promoted"
                trig_ref = tr[FEATURES]
                trig_ref_scores = res["model"].predict_proba(trig_ref)[:, 1]
                trig_baseline = res["metrics"]["auc"]
            else:
                action = "retrained, gate FAILED: " + "; ".join(g.reasons)

        rows.append({"month": m, "auc_never": round(auc["never"], 4), "auc_scheduled": round(auc["scheduled"], 4),
                     "auc_triggered": round(auc["triggered"], 4), "status": rep.status,
                     "psi_monthly_charges": round(rep.feature_psi["monthly_charges"], 3),
                     "psi_payment_method": round(rep.feature_psi["payment_method"], 3),
                     "psi_prediction": round(rep.prediction_psi, 3), "actual_churn": round(actual, 4),
                     "pred_churn_never": round(pred_rate["never"], 4), "pred_churn_triggered": round(pred_rate["triggered"], 4), "reasons": rep.reasons, "action": action})
        print(f"month {m:2d}  AUC never={auc['never']:.3f} scheduled={auc['scheduled']:.3f} triggered={auc['triggered']:.3f}"
              f"  churn actual={actual:.3f} pred never={pred_rate['never']:.3f} trig={pred_rate['triggered']:.3f}"
              f"  status={rep.status:7s} {action}", flush=True)

    summary = {k: round(sum(r[f"auc_{k}"] for r in rows) / len(rows), 4) for k in ("never", "scheduled", "triggered")}
    out = {"months": rows, "mean_auc": summary, "retrains": retrains, "drift_start": a.drift_start,
           "rows_per_month": a.rows, "runtime_s": round(time.perf_counter() - t0, 1)}
    print("mean AUC", summary, "retrains", retrains)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--months", type=int, default=12)
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--drift-start", type=int, default=5)
    p.add_argument("--out")
    main(p.parse_args())
