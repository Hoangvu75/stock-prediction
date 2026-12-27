#!/usr/bin/env bash
# Draws one exported evening with the reports image, as restricted as in the cluster:
#   tests/image-reports.sh <image>
set -euo pipefail

image=$1
suffix=$$
network="sp-reports-$suffix"
ui="sp-reports-ui-$suffix"
volume="sp-reports-export-$suffix"

cleanup() {
  docker rm -f "$ui" >/dev/null 2>&1 || true
  docker network rm "$network" >/dev/null 2>&1 || true
  docker volume rm "$volume" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create "$network" >/dev/null
docker volume create "$volume" >/dev/null
docker run --rm --user 0 --volume "$volume:/export" --entrypoint chown "$image" 10001:10001 /export

docker run --detach --name "$ui" --network "$network" --publish 127.0.0.1::8000 \
  --read-only --tmpfs /tmp --tmpfs /workspace:uid=10001 \
  --cap-drop ALL --security-opt no-new-privileges \
  --user 10001:10001 --entrypoint evidently \
  "$image" ui --workspace /workspace --host 0.0.0.0 --port 8000 >/dev/null

port=$(docker port "$ui" 8000/tcp | awk -F: '{print $NF}')
url="http://127.0.0.1:$port"
for _ in $(seq 1 80); do
  if curl --silent --fail --max-time 1 "$url/api/version" >/dev/null; then
    break
  fi
  sleep 0.25
done
curl --silent --fail --max-time 2 "$url/api/version" >/dev/null

docker run --rm --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges --user 10001:10001 \
  --volume "$volume:/export" --entrypoint python "$image" -c '
from pathlib import Path
import pandas as pd

folder = Path("/export")
session = folder / "2026-12-25"
session.mkdir(parents=True)
(folder / "references").mkdir()
pd.DataFrame({"symbol": ["AAA", "BBB"], "ret_5": [0.0, 0.1]}).to_parquet(
    session / "session.parquet", index=False
)
pd.DataFrame(
    {
        "feature": ["ret_5"],
        "distance": [0.2],
        "distance_limit": [1.0],
        "spread": [0.5],
        "spread_limit": [0.1],
        "median": [0.05],
        "learned_median": [0.0],
        "verdict": ["usual"],
        "model_version": [8],
    }
).to_parquet(session / "compared.parquet", index=False)
pd.DataFrame(
    {
        "symbol": ["AAA", "BBB"],
        "date": pd.to_datetime(["2026-01-02", "2026-01-02"]),
        "ret_5": [0.0, 0.2],
    }
).to_parquet(folder / "references" / "8.parquet", index=False)
'

docker run --rm --network "$network" --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges --user 10001:10001 \
  --volume "$volume:/export:ro" \
  "$image" /export --url "http://$ui:8000"

python3 - "$url" <<'PY'
import json
import sys
import urllib.request

url = sys.argv[1]
projects = json.load(urllib.request.urlopen(url + "/api/v2/projects", timeout=5))
named = [project for project in projects if project["name"] == "Features of every evening"]
assert len(named) == 1, projects
snapshots = json.load(
    urllib.request.urlopen(url + f"/api/projects/{named[0]['id']}/snapshots", timeout=5)
)
assert len(snapshots) == 1, snapshots
assert snapshots[0]["tags"] == ["2026-12-25"], snapshots
PY

docker run --rm --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges --user 10001:10001 \
  --volume "$volume:/export" \
  "$image" /export --html /export/report.html --session 2026-12-25

docker run --rm --user 10001:10001 --volume "$volume:/export:ro" --entrypoint python "$image" -c '
from pathlib import Path
html = Path("/export/report.html")
assert html.is_file() and html.stat().st_size > 0
'
