# mlops-in-practice

A small, complete MLOps loop you can run on a laptop: **reproducible training → experiment tracking → model registry with quality gates → serving with shadow mode → drift and calibration monitoring → gated retraining**, built on MLflow 3, scikit-learn and FastAPI.

Companion code for the article series **"MLOps in Practice"** by [Basil Chacko Mathew](https://basilchackomathew.com):

1. From notebook to a reproducible training pipeline
2. Model registry, quality gates and safe deployment
3. Monitoring, drift and retraining that actually works

```
 data ──▶ validate ──▶ train ──▶ MLflow run (params, metrics, data fingerprint, git sha, model)
                                         │
                                         ▼
                        registry: churn@challenger ──▶ quality gate on fresh data
                                                            │ pass
                                                            ▼
            serving loads churn@champion ◀── promote (old champion kept as @previous)
                 │  logs every prediction (+ shadow challenger score)
                 ▼
        monitoring: PSI per feature · prediction drift · AUC · calibration
                 │ retrain
                 └────────────▶ back to train
```

## Quick start

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db

pytest -q                                   # 6 tests
python scripts/pipeline.py                  # validate -> train -> gate -> promote
python scripts/simulate.py --months 12      # a year in production, three strategies
uvicorn serve.app:app --port 8000           # serves models:/churn@champion
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## A year in production (`scripts/simulate.py`)

Synthetic churn data, 5,000 customers a month. From month 5, prices rise, customers grow more price-sensitive (concept drift), and a new payment method appears. Three strategies on the same data:

| strategy | retrains | mean AUC | mean \|calibration error\| |
|---|---|---|---|
| never retrain | 0 | 0.790 | 0.052 |
| retrain every month, no gate | 12 | 0.812 | – |
| monitor + retrain when triggered, gated | **2** | 0.805 | 0.025 |

- The new payment method pushed `payment_method` PSI to **1.59** in month 6, the first month after drift began; monitoring triggered retraining that month.
- The stale model's AUC *rose* over the year (churn got easier to rank) while its predicted churn rate fell 12 points behind reality. Without a calibration check, the first version of the monitor sat on "warn" for five months. `results/simulation_no_calibration_check.json` keeps that run.

## Layout

```
mlops/
  data.py       drifting data generator, validation, dataset fingerprints
  train.py      reproducible training, MLflow logging, registration (skops-safe)
  registry.py   quality gate, promote, rollback via MLflow aliases
  monitor.py    PSI (numeric + categorical), prediction drift, AUC, calibration
serve/app.py    FastAPI: champion by alias, prediction log, shadow challenger, reload
scripts/        pipeline.py (CI/CD entry point), simulate.py
results/        simulation output
```

MIT licensed.
