from datetime import datetime, tzinfo
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlparse

import mlflow
import numpy as np
import pandas as pd
import pytest

from stock_prediction import registry
from stock_prediction.evaluation import HOLDOUT_START
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel, LinearModel, ZeroReturn
from tests.conftest import pass_gate, register_lightgbm

DAYS = pd.bdate_range("2025-01-01", "2026-01-30")


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([["AAA", "BBB", "CCC"], DAYS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    frame = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    frame["target"] = 0.01 * frame["ret_5"] + rng.normal(0, 0.03, len(frame))
    return frame


@pytest.fixture
def code_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """An empty MLflow store, and version tags that do not depend on the real repository."""
    monkeypatch.chdir(tmp_path)
    tags = {"git_dirty": "false", "features_md5": "abc"}
    monkeypatch.setattr(registry, "version_tags", lambda files: tags)
    return tags


def test_uncommitted_code_registers_nothing(data: pd.DataFrame, code_state: dict[str, str]) -> None:
    code_state["git_dirty"] = "true"

    with pytest.raises(registry.UncommittedCodeError, match="commit them first"):
        registry.train_and_register(data, [], "ridge", LinearModel)

    assert mlflow.MlflowClient().search_registered_models() == []


@pytest.mark.usefixtures("code_state")
def test_a_model_without_a_flavour_registers_nothing(data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="ZeroReturn"):
        registry.train_and_register(data, [], "zero", ZeroReturn)

    assert mlflow.MlflowClient().search_registered_models() == []


# Two settings per model that give different predictions, and the MLflow flavour it is saved in
VARIANTS: dict[str, tuple[type[LinearModel | LightGbmModel], list[dict[str, float]], str]] = {
    "ridge": (LinearModel, [{"alpha": 1.0}, {"alpha": 1e5}], "sklearn"),
    "lightgbm": (
        LightGbmModel,
        [{"n_estimators": 5, "num_leaves": 4}, {"n_estimators": 20, "num_leaves": 8}],
        "lightgbm",
    ),
}


@pytest.mark.usefixtures("code_state")
@pytest.mark.parametrize("name", VARIANTS)
def test_register_promote_predict_and_roll_back(data: pd.DataFrame, name: str) -> None:
    model_class, (first, second), flavour = VARIANTS[name]
    latest = data[data["date"] == DAYS[-1]]

    def expected(params: dict[str, float]) -> np.ndarray:
        model = model_class(**params)
        model.fit(data, data["target"])
        return model.predict(latest)

    versions = [
        registry.train_and_register(data, [], name, partial(model_class, **params))
        for params in (first, second)
    ]

    assert versions == [1, 2]
    assert not np.allclose(expected(first), expected(second))
    with pytest.raises(mlflow.MlflowException, match="champion"):
        registry.champion()
    with pytest.raises(registry.GateNotPassedError, match="gate --version 1"):
        registry.promote(1)
    # promote 1, move on to 2, roll back to 1
    for version, previous, params in ((1, None, first), (2, 1, second), (1, 2, first)):
        assert registry.promote(version, skip_gate=True) == previous
        assert registry.champion() == version
        predictions = registry.predict_with(version, latest)
        assert list(predictions.columns) == ["date", "symbol", "prediction", "model_version"]
        np.testing.assert_allclose(predictions["prediction"], expected(params))
        assert (predictions["model_version"] == version).all()

    uri = f"models:/{registry.MODEL_NAME}/2"
    assert flavour in mlflow.models.get_model_info(uri).flavors
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, "2").run_id
    assert run_id is not None
    run = client.get_run(run_id)
    assert run.info.run_name == name
    assert run.data.params["model"] == name
    for key, value in second.items():
        assert run.data.params[key] == str(value)
    assert run.data.params["train_end"] == str(DAYS[-1].date())
    assert run.data.tags["features_md5"] == "abc"
    assert {"mae", "direction", "rank_ic"} <= set(run.data.metrics)
    for skip_gate in (False, True):
        with pytest.raises(mlflow.MlflowException):
            registry.promote(3, skip_gate=skip_gate)
    with pytest.raises(mlflow.MlflowException, match="schema"):
        registry.predict_with(1, latest.assign(rsi_14="high"))


@pytest.mark.usefixtures("code_state")
def test_sessions_after_the_test_period_change_the_model_but_not_its_score(
    data: pd.DataFrame,
) -> None:
    changed = data.copy()
    newest = changed["date"] >= HOLDOUT_START
    changed.loc[newest, "target"] = -10 * changed.loc[newest, "ret_5"]
    latest = data[data["date"] == DAYS[-1]]

    scores, predictions = [], []
    client = mlflow.MlflowClient()
    for frame in (data, changed):
        version = registry.train_and_register(frame, [], "ridge", LinearModel)
        run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
        assert run_id is not None
        scores.append(client.get_run(run_id).data.metrics)
        registry.promote(version, skip_gate=True)
        predictions.append(registry.predict_with(version, latest)["prediction"])

    assert scores[0] == scores[1]
    assert not np.allclose(predictions[0], predictions[1])


@pytest.mark.usefixtures("code_state")
def test_the_champion_of_a_moment_in_the_past(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = ""

    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return datetime.fromisoformat(now).astimezone(tz)

    monkeypatch.setattr(registry, "datetime", FixedTime)
    for _ in range(3):
        registry.train_and_register(data, [], "ridge", LinearModel)
    # the last one is the champion already, so nothing changes on Saturday
    for day, version in ((21, 1), (23, 2), (25, 1), (26, 1)):
        now = f"2026-12-{day}T10:00:00+07:00"
        registry.promote(version, skip_gate=True)

    def champion_at(moment: str) -> int:
        return registry.champion_at(datetime.fromisoformat(moment))

    with pytest.raises(registry.NoChampionError, match="2026-12-21 09:59"):
        champion_at("2026-12-21T09:59:59+07:00")
    assert champion_at("2026-12-21T10:00:00+07:00") == 1
    assert champion_at("2026-12-23T09:59:59+07:00") == 1
    assert champion_at("2026-12-23T03:00:00+00:00") == 2
    assert champion_at("2026-12-24T19:00:00+07:00") == 2
    assert champion_at("2027-01-01T19:00:00+07:00") == 1
    tags = mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, "1").tags
    assert tags["champion_since"] == "2026-12-21T10:00:00+07:00 2026-12-25T10:00:00+07:00"


def _staging(version: int) -> str | None:
    tags = mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, str(version)).tags
    return tags.get(registry.STAGING_TAG)


@pytest.mark.usefixtures("code_state")
def test_check_staging_needs_the_gate_and_a_passed_verdict(data: pd.DataFrame) -> None:
    version = register_lightgbm(data)

    with pytest.raises(registry.GateNotPassedError, match="has not passed the gate"):
        registry.check_staging(version)
    with pytest.raises(registry.GateNotPassedError, match="not checked"):
        registry.check_staging(version)

    pass_gate(version)
    with pytest.raises(
        registry.StagingNotPassedError, match="has not passed in staging"
    ) as missing:
        registry.check_staging(version)
    assert "staging.yaml of stock-prediction-gitops" in str(missing.value)
    assert "not checked" in str(missing.value)

    registry.set_staging(version, "checking")
    assert _staging(version) == "checking"
    with pytest.raises(registry.StagingNotPassedError, match="verdict: checking"):
        registry.check_staging(version)

    registry.set_staging(version, "failed")
    with pytest.raises(registry.StagingNotPassedError, match="verdict: failed"):
        registry.check_staging(version)

    registry.set_staging(version, "passed")
    registry.check_staging(version)
    assert _staging(version) == "passed"


COMMIT = "abcdef0123456789"


@pytest.mark.usefixtures("code_state")
def test_an_unknown_image_is_refused_although_the_version_passed(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    registry.set_staging(version, "passed")
    monkeypatch.setenv("STOCK_PREDICTION_COMMIT", COMMIT)

    with pytest.raises(
        registry.StagingNotPassedError,
        match=r"this image \(commit abcdef0\) has not passed in staging yet",
    ):
        registry.check_staging(version)

    other = register_lightgbm(data)
    pass_gate(other)
    registry.pass_staging(other)
    registry.check_staging(version)
    tags = mlflow.MlflowClient().get_registered_model(registry.MODEL_NAME).tags
    assert tags[f"staging_{COMMIT[:12]}"] == "passed"

    registry.set_staging(other, "failed")
    registry.check_staging(version)
    assert (
        mlflow.MlflowClient()
        .get_registered_model(registry.MODEL_NAME)
        .tags[f"staging_{COMMIT[:12]}"]
        == "passed"
    )


@pytest.mark.usefixtures("code_state")
def test_without_a_commit_only_the_version_counts(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STOCK_PREDICTION_COMMIT", raising=False)
    version = register_lightgbm(data)
    pass_gate(version)
    registry.set_staging(version, "passed")

    registry.check_staging(version)


@pytest.mark.usefixtures("code_state")
def test_a_trained_version_keeps_the_rows_it_learned_from(data: pd.DataFrame) -> None:
    version = register_lightgbm(data)

    learned = registry.learned_from(version)

    assert list(learned.columns) == ["symbol", "date", *FEATURES]
    pd.testing.assert_frame_equal(
        learned.reset_index(drop=True),
        data.loc[:, ["symbol", "date", *FEATURES]].reset_index(drop=True),
    )


@pytest.mark.usefixtures("code_state")
def test_predict_uses_the_columns_of_the_version(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = register_lightgbm(data)
    # A feature that new versions no longer learn from
    monkeypatch.setattr(registry, "FEATURES", FEATURES[:-1])
    latest = data[data["date"] == DAYS[-1]]
    expected = registry.predict_with(version, latest)

    extra = registry.predict_with(version, latest.assign(ret_3=0.1))
    pd.testing.assert_frame_equal(extra, expected)
    other_order = registry.predict_with(version, latest[list(reversed(latest.columns))])
    pd.testing.assert_frame_equal(other_order, expected)


@pytest.mark.usefixtures("code_state")
@pytest.mark.parametrize(
    ("dropped", "needed"),
    [(["day_of_week"], "day_of_week"), (["month", "rsi_14"], "rsi_14, month")],
)
def test_predict_names_the_features_the_version_needs(
    data: pd.DataFrame, dropped: list[str], needed: str
) -> None:
    version = register_lightgbm(data)
    latest = data[data["date"] == DAYS[-1]].drop(columns=dropped)

    with pytest.raises(registry.MissingFeaturesError) as error:
        registry.predict_with(version, latest)

    assert str(error.value) == f"version {version} needs {needed}, which the features do not have"


@pytest.mark.usefixtures("code_state")
def test_a_run_without_the_reference_raises(data: pd.DataFrame) -> None:
    version = register_lightgbm(data)
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
    assert run_id is not None
    folder = Path(unquote(urlparse(client.get_run(run_id).info.artifact_uri).path))
    (folder / registry.REFERENCE).unlink()

    with pytest.raises(
        registry.NoReferenceError,
        match=f"version {version} has no reference.parquet",
    ):
        registry.learned_from(version)
