from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from stock_prediction import registry
from stock_prediction.evaluation import HOLDOUT_START
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel, LinearModel, ZeroReturn
from stock_prediction.target import HORIZON

DAYS = pd.bdate_range("2025-01-01", "2026-01-30")
LAST_TRAINED = DAYS[DAYS < HOLDOUT_START][-HORIZON - 1]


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
    # A model that used the holdout, or a target ending in it, would be useless after this
    changed = data.copy()
    changed.loc[changed["date"] > LAST_TRAINED, ["target", *FEATURES]] = 1e6
    latest = data[data["date"] == DAYS[-1]]
    trained_on = data[data["date"] <= LAST_TRAINED]

    def expected(params: dict[str, float]) -> np.ndarray:
        model = model_class(**params)
        model.fit(trained_on, trained_on["target"])
        return model.predict(latest)

    versions = [
        registry.train_and_register(changed, [], name, partial(model_class, **params))
        for params in (first, second)
    ]

    assert versions == [1, 2]
    assert not np.allclose(expected(first), expected(second))
    with pytest.raises(mlflow.MlflowException, match="champion"):
        registry.predict_with_champion(latest)
    # promote 1, move on to 2, roll back to 1
    for version, previous, params in ((1, None, first), (2, 1, second), (1, 2, first)):
        assert registry.promote(version) == previous
        predictions = registry.predict_with_champion(latest)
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
    assert run.data.params["train_end"] == str(LAST_TRAINED.date())
    assert run.data.tags["features_md5"] == "abc"
    assert {"mae", "direction", "rank_ic"} <= set(run.data.metrics)
    with pytest.raises(mlflow.MlflowException):
        registry.promote(3)
    with pytest.raises(mlflow.MlflowException, match="schema"):
        registry.predict_with_champion(latest.assign(rsi_14="high"))
