import json
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_prediction import registry, serving
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel

DAYS = pd.bdate_range("2025-01-01", "2026-01-30")
SERVICE = "returns"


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


def _register(data: pd.DataFrame) -> int:
    return registry.train_and_register(
        data, [], "lightgbm", partial(LightGbmModel, n_estimators=5, num_leaves=4)
    )


def _pass(version: int) -> None:
    mlflow.MlflowClient().set_model_version_tag(
        registry.MODEL_NAME, str(version), registry.GATE_TAG, registry.GATE_PASSED
    )


def _instances(rows: pd.DataFrame) -> list[dict[str, float | int]]:
    records = rows[list(FEATURES)].to_dict("records")
    return [{str(name): _plain(value) for name, value in record.items()} for record in records]


def _plain(value: object) -> float | int:
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    raise TypeError(value)


@pytest.mark.usefixtures("code_state")
def test_predictions_match_predict_with_even_when_keys_are_shuffled(
    data: pd.DataFrame, tmp_path: Path
) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    latest = data[data["date"] == DAYS[-1]]
    expected = registry.predict_with(version, latest)
    client = TestClient(serving.create_app(SERVICE, directory))

    ready = client.get(f"/v1/models/{SERVICE}")
    assert ready.status_code == 200
    assert ready.json() == {"name": SERVICE, "ready": True, "version": version}

    instances = _instances(latest)
    response = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == version
    assert body["predictions"] == expected["prediction"].tolist()

    shuffled = [dict(reversed(list(instance.items()))) for instance in instances]
    again = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": shuffled})
    assert again.json()["predictions"] == body["predictions"]

    whole = [dict(instance, day_of_week=float(instance["day_of_week"])) for instance in instances]
    as_float = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": whole})
    assert as_float.json()["predictions"] == body["predictions"]


@pytest.mark.usefixtures("code_state")
def test_another_model_name_is_not_found(data: pd.DataFrame, tmp_path: Path) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    client = TestClient(serving.create_app(SERVICE, directory))
    instance = _instances(data[data["date"] == DAYS[-1]].head(1))

    assert client.get("/v1/models/other").status_code == 404
    assert client.post("/v1/models/other:predict", json={"instances": instance}).status_code == 404
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def _bad_instances(instance: dict[str, float | int]) -> list[tuple[object, str]]:
    missing = dict(instance)
    del missing["rsi_14"]
    unknown = dict(instance, weekday=1)
    return [
        ([], "instances"),
        ([missing], "rsi_14"),
        ([unknown], "weekday"),
        ([dict(instance, ret_1=None)], "ret_1"),
        ([dict(instance, ret_5="high")], "ret_5"),
        ([dict(instance, ret_10=True)], "ret_10"),
        ([instance, dict(instance, day_of_week=4.5)], "day_of_week"),
        ([dict(instance, day_of_week=2**32)], "day_of_week"),
        ([dict(instance, ret_20=10**400)], "ret_20"),
    ]


@pytest.mark.usefixtures("code_state")
def test_bad_input_is_refused_and_names_the_feature(data: pd.DataFrame, tmp_path: Path) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    client = TestClient(serving.create_app(SERVICE, directory))
    instance = _instances(data[data["date"] == DAYS[-1]].head(1))[0]

    for instances, feature in _bad_instances(instance):
        response = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})
        assert response.status_code == 422
        assert feature in response.json()["detail"]

    for value in (float("nan"), float("inf")):
        raw = json.dumps({"instances": [dict(instance, ret_1=value)]}, allow_nan=True)
        response = client.post(
            f"/v1/models/{SERVICE}:predict",
            content=raw,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
        assert "ret_1" in response.json()["detail"]

    second = client.post(
        f"/v1/models/{SERVICE}:predict",
        json={"instances": [instance, {k: v for k, v in instance.items() if k != "month"}]},
    )
    assert second.status_code == 422
    assert "1" in second.json()["detail"]
    assert "month" in second.json()["detail"]


@pytest.mark.usefixtures("code_state")
def test_fetch_model_writes_the_model_and_registry_json(data: pd.DataFrame, tmp_path: Path) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    directory.mkdir()

    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)

    assert (directory / "MLmodel").is_file()
    assert json.loads((directory / "registry.json").read_text(encoding="utf-8")) == {
        "name": registry.MODEL_NAME,
        "version": version,
    }


@pytest.mark.usefixtures("code_state")
@pytest.mark.parametrize("verdict", [None, "failed"])
def test_fetch_model_refuses_a_version_that_has_not_passed(
    data: pd.DataFrame, tmp_path: Path, verdict: str | None
) -> None:
    version = _register(data)
    if verdict is not None:
        mlflow.MlflowClient().set_model_version_tag(
            registry.MODEL_NAME, str(version), registry.GATE_TAG, verdict
        )
    directory = tmp_path / "model"

    with pytest.raises(registry.GateNotPassedError, match=f"version {version}"):
        serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)

    assert not (directory / "registry.json").exists()


@pytest.mark.parametrize(
    "uri",
    [
        "mlflow://vn30-return-5d",
        "mlflow://vn30-return-5d/0",
        "mlflow://vn30-return-5d/-1",
        "mlflow://vn30-return-5d/1.0",
        "mlflow://vn30-return-5d/01",
        "mlflow://vn30-return-5d/²",
        "mlflow://vn30-return-5d/1/model",
        "s3://vn30-return-5d/1",
        "models:/vn30-return-5d/1",
        "mlflow:///1",
    ],
)
def test_fetch_model_refuses_a_bad_uri(tmp_path: Path, uri: str) -> None:
    with pytest.raises(serving.InvalidUriError, match="mlflow://name/version"):
        serving.fetch_model(uri, tmp_path / "model")
    assert not (tmp_path / "model" / "registry.json").exists()


def test_a_model_without_a_signature_is_refused_at_start(
    data: pd.DataFrame, tmp_path: Path
) -> None:
    model = LightGbmModel(n_estimators=5, num_leaves=4)
    model.fit(data, data["target"])
    directory = tmp_path / "model"
    mlflow.lightgbm.save_model(model.regressor.booster_, path=str(directory))
    (directory / "registry.json").write_text(
        json.dumps({"name": registry.MODEL_NAME, "version": 1}), encoding="utf-8"
    )

    with pytest.raises(serving.NoSignatureError, match="signature"):
        serving.create_app(SERVICE, directory)
