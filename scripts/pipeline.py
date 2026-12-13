"""One pipeline run, as CI/CD or a scheduler would call it.

python scripts/pipeline.py --train-months 0 1 --holdout-month 2

Steps: generate/load data -> validate -> train + log + register (challenger)
-> quality gate on fresh holdout -> promote, or stop with a non-zero exit code.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mlops import registry  # noqa: E402
from mlops.data import generate_month, validate  # noqa: E402
from mlops.train import train  # noqa: E402


def main(a) -> int:
    tr = pd.concat([generate_month(m, n=a.rows) for m in a.train_months])
    hold = generate_month(a.holdout_month, n=a.rows)
    for name, df in (("train", tr), ("holdout", hold)):
        rep = validate(df)
        print(f"validate {name}: ok={rep.ok} errors={rep.errors} warnings={rep.warnings}")
        if not rep.ok:
            return 2
    res = train(tr, hold, tags={"trigger": a.trigger})
    print("trained challenger v" + res["version"], json.dumps({k: round(v, 4) for k, v in res["metrics"].items()}))
    g = registry.gate(hold)
    print("gate:", "PASSED" if g.passed else "FAILED", g.reasons)
    if not g.passed:
        return 1
    print("promoted v" + registry.promote() + " to champion")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-months", type=int, nargs="+", default=[0, 1])
    p.add_argument("--holdout-month", type=int, default=2)
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--trigger", default="manual")
    sys.exit(main(p.parse_args()))
