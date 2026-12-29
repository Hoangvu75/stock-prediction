#!/usr/bin/env bash
# Runs the weekly training on made-up prices inside a training image, as restricted as in the cluster:
#   tests/image-training.sh <image>
# GitHub, R2 and MLflow are folders here.
set -euo pipefail

docker run --rm --interactive --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp --tmpfs /work:exec,uid=10001 --workdir /work \
  --volume "$PWD:/checkout:ro" \
  --env MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db \
  --env DVC_SITE_CACHE_DIR=/tmp/dvc --env DVC_NO_ANALYTICS=1 \
  --entrypoint bash "$1" -euo pipefail <<'SCRIPT'
git config --global safe.directory /checkout/.git # belongs to another user
git clone --quiet --bare /checkout github.git
git clone --quiet github.git repo
cd repo
base=$(git rev-parse HEAD)
dvc remote add --quiet --local --default folder /work/r2
mkdir --parents data/raw
python tests/fake_prices.py

dvc add --quiet data/raw/prices_dnse.parquet
dvc repro
scripts/snapshot.sh /tmp/commit
commit=$(cat /tmp/commit)
echo "--- the same again: another commit or tag would be a mistake"
scripts/snapshot.sh /tmp/again
cmp /tmp/commit /tmp/again
test "$(git ls-remote --tags origin 'data-*' | wc -l)" = 1
test "$(git ls-remote origin "refs/tags/data-20260331-${commit:0:7}" | cut -f 1)" = "$commit"
test "$(git rev-parse "$commit^")" = "$base"

echo "--- train on it"
STOCK_PREDICTION_COMMIT=$commit stock-prediction train --version-file /tmp/version
stock-prediction gate --version "$(cat /tmp/version)" || true # nothing can be learned from random prices

echo "--- rebuild it somewhere else, from the commit in MLflow"
commit=$(python -c '
import mlflow
version = mlflow.MlflowClient().get_model_version("vn30-return-5d", "1")
print(mlflow.get_run(version.run_id).data.tags["mlflow.source.git.commit"])')
git clone --quiet /work/github.git /work/elsewhere
md5sum data/raw/*.parquet data/features/*.parquet data/evaluation/*.parquet >/tmp/md5
cd /work/elsewhere
dvc remote add --quiet --local --default folder /work/r2
git switch --quiet --detach "$commit"
dvc pull --quiet dvc.yaml data/raw/prices_dnse.parquet.dvc
md5sum --check /tmp/md5
dvc status dvc.yaml data/raw/prices_dnse.parquet.dvc | tee /tmp/status
grep --quiet "up to date" /tmp/status
SCRIPT
