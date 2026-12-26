"""Fetch a gated model version, then serve it with KServe's V1 protocol."""

import json
import re
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow.types import DataType
from mlflow.types.schema import Schema
from prometheus_client import CollectorRegistry, Counter, Histogram

from stock_prediction.registry import GATE_PASSED, GATE_TAG, GateNotPassedError
from stock_prediction.tracking import image_commit

# Latency of one symbol is a few milliseconds; the long buckets catch a stall
_SECONDS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 1)
# Narrow around zero, because most predictions are a fraction of a percent
_NEAR_ZERO = [step / 1000 for step in range(-10, 11)]
_RETURNS = (-0.1, -0.05, -0.03, -0.02, *_NEAR_ZERO, 0.02, 0.03, 0.05, 0.1)

INTEGER_TYPES = {DataType.integer, DataType.long}


class InvalidUriError(Exception):
    """The URI is not a registered model name and a version number."""


class NoSignatureError(Exception):
    """The model has no input signature, so a request cannot be checked against it."""


def _parse_uri(uri: str) -> tuple[str, int]:
    match = re.fullmatch(r"mlflow://([^/?#]+)/([1-9][0-9]*)", uri)
    if match is None:
        raise InvalidUriError(f"URI must look like mlflow://name/version, not {uri}")
    return match[1], int(match[2])


def fetch_model(uri: str, directory: Path) -> None:
    """Download a gated model version into directory, then record its name and version."""
    name, version = _parse_uri(uri)
    tags = mlflow.MlflowClient().get_model_version(name, str(version)).tags
    verdict = tags.get(GATE_TAG)
    if verdict != GATE_PASSED:
        raise GateNotPassedError(
            f"version {version} has not passed the gate (verdict: {verdict or 'not checked'})"
        )
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{name}/{version}", dst_path=str(directory)
    )
    # Last, so a failed download never looks like a finished one
    (directory / "registry.json").write_text(
        json.dumps({"name": name, "version": version}) + "\n", encoding="utf-8"
    )


def _columns(schema: Schema) -> list[tuple[str, DataType, Any]]:
    if not schema.has_input_names():
        raise NoSignatureError("the model has no input signature")
    columns = []
    for spec, dtype in zip(schema.inputs, schema.pandas_types(), strict=True):
        if spec.name is None or not isinstance(spec.type, DataType):
            raise NoSignatureError("the model has no input signature")
        columns.append((spec.name, spec.type, dtype))
    return columns


def _number(value: object, kind: DataType) -> bool:
    # bool is a subclass of int, and JSON NaN and Infinity arrive as floats
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    if kind in INTEGER_TYPES:
        # Larger ones do not fit the column, and would silently become another number
        return abs(value) < 2**31 and value == int(value)
    return abs(value) <= sys.float_info.max


def _frame(instances: object, columns: list[tuple[str, DataType, Any]]) -> pd.DataFrame:
    if not isinstance(instances, list) or not instances:
        raise HTTPException(status_code=422, detail="instances must be a non-empty list")
    names = [name for name, _, _ in columns]
    expected = set(names)
    rows: list[dict[str, int | float]] = []
    for index, instance in enumerate(instances):
        if not isinstance(instance, dict):
            raise HTTPException(status_code=422, detail=f"instance {index} must be an object")
        missing = sorted(expected - instance.keys())
        unknown = sorted(instance.keys() - expected)
        if missing or unknown:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"instance {index}: missing {', '.join(missing) or 'none'}; "
                    f"unknown {', '.join(unknown) or 'none'}"
                ),
            )
        row: dict[str, int | float] = {}
        for name, kind, _ in columns:
            value = instance[name]
            if not _number(value, kind):
                raise HTTPException(
                    status_code=422,
                    detail=f"instance {index}: {name} must be a finite number of the right kind",
                )
            row[name] = int(value) if kind in INTEGER_TYPES else float(value)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=names)
    for name, _, dtype in columns:
        # The signature's dtype, not pandas' guess: integer columns are int32, not int64
        frame[name] = frame[name].astype(dtype)
    return frame


def create_app(name: str, model_dir: Path) -> FastAPI:
    """Load the model once; refuse to start if a request could not be checked."""
    model = mlflow.pyfunc.load_model(str(model_dir))
    signature = model.metadata.signature
    if signature is None or signature.inputs is None:
        raise NoSignatureError("the model has no input signature")
    columns = _columns(signature.inputs)
    recorded = json.loads((model_dir / "registry.json").read_text(encoding="utf-8"))
    version = int(recorded["version"])
    label = str(version)
    # Own registry: two apps can live in one process, as in the tests
    metrics = CollectorRegistry()
    requests = Counter(
        "model_requests",
        "Predict calls by HTTP status",
        ["version", "status"],
        registry=metrics,
    )
    seconds = Histogram(
        "model_request_seconds",
        "Seconds to answer a predict call",
        ["version"],
        registry=metrics,
        buckets=_SECONDS,
    )
    predicted_return = Histogram(
        "model_predicted_return",
        "Predicted returns. They can be negative, so the sum is not a counter",
        ["version"],
        registry=metrics,
        buckets=_RETURNS,
    )
    # Prometheus cannot see the first increase of a series that is born with a value
    for status in ("200", "422", "500"):
        requests.labels(version=label, status=status)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.metrics = metrics

    def require(model_name: str) -> None:
        if model_name != name:
            raise HTTPException(status_code=404, detail="model not found")

    @app.middleware("http")
    async def counted(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not request.url.path.endswith(":predict"):
            return await call_next(request)
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            requests.labels(version=label, status="500").inc()
            seconds.labels(version=label).observe(perf_counter() - started)
            raise
        requests.labels(version=label, status=str(response.status_code)).inc()
        seconds.labels(version=label).observe(perf_counter() - started)
        return response

    @app.get("/v1/models/{model_name}")
    def ready(model_name: str) -> dict[str, str | bool | int | None]:
        require(model_name)
        # The smoke test waits for this commit, not only for the version
        return {"name": name, "ready": True, "version": version, "commit": image_commit()}

    @app.post("/v1/models/{model_name}:predict")
    def predict(model_name: str, body: dict[str, Any]) -> dict[str, list[float] | int]:
        require(model_name)
        frame = _frame(body.get("instances"), columns)
        # Same values as pyfunc on these rows; the list is only for JSON
        predicted = np.asarray(model.predict(frame), dtype="float64").reshape(-1)
        for value in predicted:
            predicted_return.labels(version=label).observe(float(value))
        return {
            "predictions": [float(value) for value in predicted],
            "model_version": version,
        }

    return app
