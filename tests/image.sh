#!/usr/bin/env bash
# Runs the pipeline on made-up prices inside an image, as restricted as in the cluster:
#   tests/image.sh <image> <commit it was built from>
set -euo pipefail

docker run --rm --interactive --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges \
  --tmpfs /tmp --tmpfs /app/data:uid=10001 --tmpfs /app/mlruns:uid=10001 \
  --volume "$PWD/tests/fake_prices.py:/tests/fake_prices.py:ro" \
  --env MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db --env EXPECTED_COMMIT="$2" \
  --entrypoint bash "$1" -euo pipefail <<'SCRIPT'
mkdir data/raw
# Before there are prices: the entry point is there, and the first thing that it misses is data
test "$(ls moves)" = $'prompt.txt\nsettings.yaml'
if said=$(explain-moves why BSR); then
  echo "explain-moves found prices that nobody wrote" >&2
  exit 1
fi
grep --fixed-strings 'data/raw/prices_dnse.parquet is missing' <<<"$said"
python -c 'from stock_prediction.moves import command as c; c.Settings.load(c.SETTINGS); c.Prompt.load(c.PROMPT)'
python /tests/fake_prices.py
stock-prediction validate
stock-prediction features
stock-prediction train
stock-prediction gate --version 1 || true # nothing can be learned from random prices
stock-prediction promote --version 1 --skip-gate --unserved
stock-prediction predict
python - <<'PYTHON'
import os

import mlflow
import pandas as pd
import psycopg
import psycopg_pool

client = mlflow.MlflowClient()
version = client.get_model_version_by_alias("vn30-return-5d", "champion")
assert version.tags["gate"] in {"passed", "failed"}, "the gate did not finish"
tags = client.get_run(version.run_id).data.tags
assert tags["mlflow.source.git.commit"] == os.environ["EXPECTED_COMMIT"]
assert tags["git_dirty"] == "false"
assert len(pd.read_parquet("data/predictions/2026-03-31.parquet")) == 30
PYTHON
# Random prices may have failed the gate; serving still needs a passed version
python - <<'PYTHON'
import mlflow

mlflow.MlflowClient().set_model_version_tag("vn30-return-5d", "1", "gate", "passed")
PYTHON
stock-prediction fetch-model mlflow://vn30-return-5d/1 /tmp/model
stock-prediction serve --name vn30-return-5d --model-dir /tmp/model --port 8080 &
python - <<'PYTHON'
import os
import time

import httpx
import pandas as pd

url = "http://127.0.0.1:8080/v1/models/vn30-return-5d"
for _ in range(60):
    try:
        if httpx.get(url, timeout=1).status_code == 200:
            break
    except httpx.HTTPError:
        pass
    time.sleep(0.5)
else:
    raise SystemExit("the model server did not answer")
assert httpx.get(url, timeout=5).json()["commit"] == os.environ["EXPECTED_COMMIT"]

features = pd.read_parquet("data/features/features.parquet")
expected = pd.read_parquet("data/predictions/2026-03-31.parquet")
session = features[features["date"] == features["date"].max()]
rows = expected[["symbol"]].merge(session, on="symbol", how="left")
skip = {"symbol", "date"}
instances = [
    {name: float(value) for name, value in row.items() if name not in skip}
    for row in rows.to_dict("records")
]
answer = httpx.post(url + ":predict", json={"instances": instances}, timeout=30)
assert answer.status_code == 200, answer.text
assert answer.json()["predictions"] == expected["prediction"].tolist()
assert answer.json()["model_version"] == 1
metrics = httpx.get("http://127.0.0.1:9090/metrics", timeout=5)
assert metrics.status_code == 200, metrics.text
counted = [
    line
    for line in metrics.text.splitlines()
    if line.startswith("model_requests_total{")
    and 'status="200"' in line
    and 'version="1"' in line
]
assert counted, metrics.text
assert float(counted[0].rsplit(" ", 1)[1]) >= 1
assert httpx.get("http://127.0.0.1:8080/metrics", timeout=5).status_code == 404
PYTHON
SCRIPT
