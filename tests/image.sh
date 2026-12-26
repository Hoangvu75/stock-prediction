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
python /tests/fake_prices.py
stock-prediction validate
stock-prediction features
stock-prediction train
stock-prediction gate --version 1 || true # nothing can be learned from random prices
stock-prediction promote --version 1 --skip-gate
stock-prediction predict
python - <<'PYTHON'
import os

import mlflow
import pandas as pd

client = mlflow.MlflowClient()
version = client.get_model_version_by_alias("vn30-return-5d", "champion")
assert version.tags["gate"] in {"passed", "failed"}, "the gate did not finish"
tags = client.get_run(version.run_id).data.tags
assert tags["mlflow.source.git.commit"] == os.environ["EXPECTED_COMMIT"]
assert tags["git_dirty"] == "false"
assert len(pd.read_parquet("data/predictions/2026-03-31.parquet")) == 30
PYTHON
SCRIPT
