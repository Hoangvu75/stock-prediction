"""Fetch a gated model version, then serve it with KServe's V1 protocol."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.types import DataType
from mlflow.types.schema import Schema

from stock_prediction.registry import GATE_PASSED, GATE_TAG, GateNotPassedError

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
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def require(model_name: str) -> None:
        if model_name != name:
            raise HTTPException(status_code=404, detail="model not found")

    @app.get("/v1/models/{model_name}")
    def ready(model_name: str) -> dict[str, str | bool | int]:
        require(model_name)
        return {"name": name, "ready": True, "version": version}

    @app.post("/v1/models/{model_name}:predict")
    def predict(model_name: str, body: dict[str, Any]) -> dict[str, list[float] | int]:
        require(model_name)
        frame = _frame(body.get("instances"), columns)
        # Same values as pyfunc on these rows; the list is only for JSON
        predicted = np.asarray(model.predict(frame), dtype="float64").reshape(-1)
        return {
            "predictions": [float(value) for value in predicted],
            "model_version": version,
        }

    return app
