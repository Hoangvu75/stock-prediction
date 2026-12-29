import json
from functools import partial
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_prediction import registry, serving
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel
from tests.conftest import DAYS, UNKNOWN, WHOLE

SERVICE = "returns"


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
    assert ready.json() == {"name": SERVICE, "ready": True, "version": version, "commit": None}

    instances = _instances(latest)
    response = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == version
    assert body["predictions"] == expected["prediction"].tolist()

    shuffled = [dict(reversed(list(instance.items()))) for instance in instances]
    again = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": shuffled})
    assert again.json()["predictions"] == body["predictions"]

    assert all(isinstance(instance[WHOLE], int) for instance in instances)
    whole = [{**instance, WHOLE: float(instance[WHOLE])} for instance in instances]
    as_float = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": whole})
    assert as_float.json()["predictions"] == body["predictions"]


@pytest.mark.usefixtures("code_state")
def test_an_extra_key_is_ignored_and_a_renamed_key_is_missing(
    data: pd.DataFrame, tmp_path: Path
) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    client = TestClient(serving.create_app(SERVICE, directory))
    latest = data[data["date"] == DAYS[-1]]
    instances = _instances(latest)
    expected = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})

    extra = [{**instance, UNKNOWN: 0.1} for instance in instances]
    response = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": extra})
    assert response.status_code == 200
    assert response.json()["predictions"] == expected.json()["predictions"]

    renamed = dict(instances[0])
    renamed[UNKNOWN] = renamed.pop(FEATURES[1])
    refused = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": [renamed]})
    assert refused.status_code == 422
    assert refused.json()["detail"] == f"instance 0: missing {FEATURES[1]}"


@pytest.mark.usefixtures("code_state")
def test_ready_answers_with_the_commit_of_the_environment(
    data: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    client = TestClient(serving.create_app(SERVICE, directory))

    assert client.get(f"/v1/models/{SERVICE}").json()["commit"] is None
    monkeypatch.setenv("STOCK_PREDICTION_COMMIT", "abcdef0123456789")
    assert client.get(f"/v1/models/{SERVICE}").json()["commit"] == "abcdef0123456789"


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
    # A feature of its own for each fault, so that the answer cannot name the right one by luck
    absent, old, null, text, boolean, huge = [name for name in FEATURES if name != WHOLE][:6]
    missing = dict(instance)
    del missing[absent]
    renamed = dict(instance)
    renamed[UNKNOWN] = renamed.pop(old)
    return [
        ([], "instances"),
        ([missing], absent),
        ([renamed], old),
        ([{**instance, null: None}], null),
        ([{**instance, text: "high"}], text),
        ([{**instance, boolean: True}], boolean),
        ([instance, {**instance, WHOLE: 4.5}], WHOLE),
        ([{**instance, WHOLE: 2**32}], WHOLE),
        ([{**instance, huge: 10**400}], huge),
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
        raw = json.dumps({"instances": [{**instance, FEATURES[0]: value}]}, allow_nan=True)
        response = client.post(
            f"/v1/models/{SERVICE}:predict",
            content=raw,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
        assert FEATURES[0] in response.json()["detail"]

    second = client.post(
        f"/v1/models/{SERVICE}:predict",
        json={"instances": [instance, {k: v for k, v in instance.items() if k != FEATURES[1]}]},
    )
    assert second.status_code == 422
    assert "1" in second.json()["detail"]
    assert FEATURES[1] in second.json()["detail"]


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


def _count(metrics: Any, version: int, status: str) -> float | None:
    value = metrics.get_sample_value(
        "model_requests_total", {"version": str(version), "status": status}
    )
    return None if value is None else float(value)


@pytest.mark.usefixtures("code_state")
def test_predict_calls_are_counted_by_status_and_prediction(
    data: pd.DataFrame, tmp_path: Path
) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    app = serving.create_app(SERVICE, directory)
    client = TestClient(app)
    latest = data[data["date"] == DAYS[-1]]
    instances = _instances(latest)
    missing = dict(instances[0])
    del missing[FEATURES[1]]

    first = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})
    second = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instances})
    refused = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": [missing]})
    raw = client.post(
        f"/v1/models/{SERVICE}:predict",
        content=b"not json",
        headers={"content-type": "application/json"},
    )
    ready = client.get(f"/v1/models/{SERVICE}")
    other = client.post("/v1/models/other:predict", json={"instances": instances})

    assert first.status_code == second.status_code == 200
    assert refused.status_code == raw.status_code == 422
    assert ready.status_code == 200
    assert other.status_code == 404
    metrics = app.state.metrics
    assert _count(metrics, version, "200") == 2
    assert _count(metrics, version, "422") == 2
    assert _count(metrics, version, "404") == 1
    assert _count(metrics, version, "500") == 0
    answers = first.json()["predictions"] + second.json()["predictions"]
    labels = {"version": str(version)}
    assert metrics.get_sample_value("model_predicted_return_count", labels) == len(answers)
    assert metrics.get_sample_value("model_predicted_return_sum", labels) == pytest.approx(
        sum(answers)
    )
    assert metrics.get_sample_value("model_request_seconds_count", labels) == 5


@pytest.mark.usefixtures("code_state")
def test_zero_status_series_exist_before_the_first_call(data: pd.DataFrame, tmp_path: Path) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    metrics = serving.create_app(SERVICE, directory).state.metrics

    for status in ("200", "422", "500"):
        assert _count(metrics, version, status) == 0


@pytest.mark.usefixtures("code_state")
def test_an_exception_in_the_model_counts_as_500(
    data: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = _register(data)
    _pass(version)
    directory = tmp_path / "model"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", directory)
    load = mlflow.pyfunc.load_model

    def broken(path: str) -> Any:
        model = load(path)

        def boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("broken")

        model.predict = boom
        return model

    monkeypatch.setattr(mlflow.pyfunc, "load_model", broken)
    app = serving.create_app(SERVICE, directory)
    client = TestClient(app, raise_server_exceptions=False)
    instance = _instances(data[data["date"] == DAYS[-1]].head(1))

    response = client.post(f"/v1/models/{SERVICE}:predict", json={"instances": instance})

    assert response.status_code == 500
    assert _count(app.state.metrics, version, "500") == 1
    assert _count(app.state.metrics, version, "200") == 0


@pytest.mark.usefixtures("code_state")
def test_two_apps_in_one_process_do_not_share_metrics(data: pd.DataFrame, tmp_path: Path) -> None:
    version = _register(data)
    _pass(version)
    first_dir, second_dir = tmp_path / "one", tmp_path / "two"
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", first_dir)
    serving.fetch_model(f"mlflow://{registry.MODEL_NAME}/{version}", second_dir)
    first = serving.create_app(SERVICE, first_dir)
    second = serving.create_app(SERVICE, second_dir)
    instance = _instances(data[data["date"] == DAYS[-1]].head(1))

    TestClient(first).post(f"/v1/models/{SERVICE}:predict", json={"instances": instance})

    assert _count(first.state.metrics, version, "200") == 1
    assert _count(second.state.metrics, version, "200") == 0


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
