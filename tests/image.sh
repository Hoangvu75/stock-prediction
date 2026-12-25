#!/usr/bin/env bash
# Runs the pipeline on made-up prices inside an image, as restricted as in the cluster:
#   tests/image.sh <image> <commit it was built from>
set -euo pipefail

docker run --rm --interactive --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges \
  --tmpfs /tmp --tmpfs /app/data:uid=10001 --tmpfs /app/mlruns:uid=10001 \
  --env MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db --env EXPECTED_COMMIT="$2" \
  --entrypoint bash "$1" -euo pipefail <<'SCRIPT'
mkdir data/raw
python - <<'PYTHON'
from pathlib import Path

import numpy as np
import pandas as pd

from stock_prediction.universe import Universe

symbols = sorted(Universe.load(Path("config/universe.yaml")).all_symbols())
days = pd.bdate_range("2024-01-01", "2026-03-31", unit="us")
moves = np.random.default_rng(0).normal(0, 0.01, (len(symbols), len(days))).clip(-0.05, 0.05)
prices = pd.MultiIndex.from_product([symbols, days], names=["symbol", "date"]).to_frame(index=False)
close = 100 * np.exp(moves.cumsum(axis=1)).ravel()
prices[["open", "high", "low", "close"]] = np.column_stack([close] * 4)
prices.assign(volume=1000).to_parquet("data/raw/prices_dnse.parquet")
PYTHON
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
