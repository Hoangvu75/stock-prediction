import json
import os
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from uuid import uuid4

import httpx
import mlflow
import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from stock_prediction import registry, rollout, serving
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel

DAYS = pd.bdate_range("2025-01-01", "2026-01-30")
CARD = Path(__file__).parents[1] / "config" / "model-card.md"

PARAMS = """\
# Hyperparameters, written by `stock-prediction tune`
ridge:
  alpha: 1.0
lightgbm:
  n_estimators: 10
  learning_rate: 0.1
  num_leaves: 4
"""


@pytest.fixture(autouse=True)
def no_mlflow_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this, tests write their runs and models to the server that the shell points to."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    # Without this, a shell inside the image would make check-staging demand that image's tag
    monkeypatch.delenv("STOCK_PREDICTION_COMMIT", raising=False)


@pytest.fixture
def params_file(tmp_path: Path) -> Path:
    """A params.yaml with few and small trees, so that the tests stay fast."""
    path = tmp_path / "params.yaml"
    path.write_text(PARAMS, encoding="utf-8")
    return path


START = """\
docker run --rm -d --name test-postgres -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=test \
postgres:18.7-alpine@sha256:8b91ad9fee480dd9c050dd82285299bd6922db2a7cf19afb00fdb936ec561ce5
"""


@pytest.fixture
def db() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    if not os.environ.get("PGHOST"):
        message = f"PostgreSQL is not configured; start one with:\n{START}"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    connection = psycopg.connect()
    connection.autocommit = True
    schema = "t" + uuid4().hex
    connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
    try:
        yield connection
    finally:
        connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        connection.close()


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([["AAA", "BBB", "CCC"], DAYS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    frame = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    # Integers, so the signature asks for them and 4.5 can be refused
    frame["day_of_week"] = frame["date"].dt.day_of_week
    frame["month"] = frame["date"].dt.month
    frame["target"] = 0.01 * frame["ret_5"] + rng.normal(0, 0.03, len(frame))
    return frame


@pytest.fixture
def code_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        registry, "version_tags", lambda files: {"git_dirty": "false", "features_md5": "abc"}
    )


def register_lightgbm(data: pd.DataFrame) -> int:
    return registry.train_and_register(
        data, [], "lightgbm", partial(LightGbmModel, n_estimators=5, num_leaves=4)
    )


def pass_gate(version: int) -> None:
    mlflow.MlflowClient().set_model_version_tag(
        registry.MODEL_NAME, str(version), registry.GATE_TAG, registry.GATE_PASSED
    )


def served(version: int, directory: Path, name: str) -> TestClient:
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    return TestClient(serving.create_app(name, directory))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]

    def advance(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(rollout, "monotonic", lambda: now[0])
    monkeypatch.setattr(rollout, "sleep", advance)
    return now


class Rewrite(httpx.BaseTransport):
    def __init__(
        self,
        inner: httpx.BaseTransport,
        change: Callable[[httpx.Request, httpx.Response], httpx.Response] | None = None,
        rewrite: Callable[[dict[str, object]], dict[str, object]] | None = None,
    ) -> None:
        self.inner = inner
        self.change = change
        self.rewrite = rewrite

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.rewrite is not None and request.method == "POST":
            payload = json.loads(request.content)
            payload["instances"] = [self.rewrite(dict(row)) for row in payload["instances"]]
            headers = [
                (key, value)
                for key, value in request.headers.multi_items()
                if key.lower() != "content-length"
            ]
            request = httpx.Request(
                request.method,
                request.url,
                headers=headers,
                content=json.dumps(payload).encode(),
            )
        response = self.inner.handle_request(request)
        if self.change is None:
            return response
        response.read()
        return self.change(request, response)

    def close(self) -> None:
        self.inner.close()
