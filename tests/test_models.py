from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_prediction.evaluation import score
from stock_prediction.features import FEATURES
from stock_prediction.models import (
    HistoricalMean,
    LightGbmModel,
    LinearModel,
    Model,
    ZeroReturn,
    load_models,
)
from tests.conftest import SIGNAL, column_rng


def random_features(symbols: list[str], seed: int) -> pd.DataFrame:
    """Random features, each on a scale of its own that is the same for every seed."""
    n = len(symbols)
    scale = {name: column_rng(f"scale of {name}").uniform(0.01, 100) for name in FEATURES}
    frame = pd.DataFrame(
        {name: column_rng(name, seed).normal(0, scale[name], n) for name in FEATURES}
    )
    days = pd.bdate_range("2020-01-01", periods=n)
    return pd.concat([pd.DataFrame({"symbol": symbols, "date": days}), frame], axis=1)


def test_zero_return_predicts_zero() -> None:
    features = random_features(["AAA", "BBB"], seed=0)
    model = ZeroReturn()
    model.fit(features, pd.Series([0.1, 0.2]))

    np.testing.assert_array_equal(model.predict(features), [0.0, 0.0])


def test_historical_mean_per_symbol_and_overall_for_unknown_symbols() -> None:
    model = HistoricalMean()
    model.fit(random_features(["AAA", "BBB", "AAA"], seed=0), pd.Series([0.1, -0.2, 0.3]))

    predictions = model.predict(random_features(["BBB", "ZZZ", "AAA"], seed=1))

    np.testing.assert_allclose(predictions, [-0.2, 0.2 / 3, 0.2])


def test_linear_model_learns_a_planted_signal() -> None:
    weights = np.array([column_rng(f"weight of {name}").normal() for name in FEATURES])
    train = random_features(["AAA", "BBB"] * 500, seed=3)
    test = random_features(["CCC"] * 200, seed=4)
    model = LinearModel()

    model.fit(train, pd.Series(train[list(FEATURES)].to_numpy() @ weights))
    predictions = test[["symbol", "date"]].assign(
        model="ridge",
        prediction=model.predict(test),
        target=test[list(FEATURES)].to_numpy() @ weights,
    )
    # one date, so the rank IC is the Spearman correlation over all rows
    predictions["date"] = test["date"].iloc[0]

    assert score(predictions, ["model"]).loc[0, "rank_ic"] == pytest.approx(1, abs=1e-3)


def test_linear_model_ignores_symbol_and_date() -> None:
    train = random_features(["AAA", "BBB"] * 50, seed=5)
    test = random_features(["AAA", "BBB"] * 10, seed=6)
    model = LinearModel()
    model.fit(train, pd.Series(np.random.default_rng(7).normal(0, 1, len(train))))

    moved = test.assign(symbol="ZZZ", date=test["date"] + pd.Timedelta(days=3650))

    np.testing.assert_array_equal(model.predict(moved), model.predict(test))


def rank_ic(model: Model, train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Rank IC on test of a model fitted on train, all rows counted as one date."""
    model.fit(train, train["target"])
    predictions = test.assign(model="m", date=test["date"].iloc[0], prediction=model.predict(test))
    value: float = score(predictions, ["model"])["rank_ic"].item()
    return value


def test_lightgbm_learns_a_relation_that_ridge_cannot() -> None:
    train = random_features(["AAA", "BBB"] * 1000, seed=8)
    test = random_features(["CCC"] * 500, seed=9)
    for frame in (train, test):
        frame["target"] = frame[SIGNAL].abs()

    assert rank_ic(LightGbmModel(n_estimators=50), train, test) > 0.9
    assert abs(rank_ic(LinearModel(), train, test)) < 0.2


def test_lightgbm_fits_the_same_model_every_time() -> None:
    train = random_features(["AAA", "BBB"] * 300, seed=10)
    target = pd.Series(np.random.default_rng(11).normal(0, 1, len(train)))
    test = random_features(["CCC"] * 100, seed=12)
    params = {"n_estimators": 20, "colsample_bytree": 0.5}
    predictions = []
    for _ in range(2):
        model = LightGbmModel(**params)
        model.fit(train, target)
        predictions.append(model.predict(test))

    assert model.params == params
    assert np.unique(predictions[0]).size > 1
    np.testing.assert_array_equal(predictions[0], predictions[1])


def test_load_models_takes_hyperparameters_from_the_file(params_file: Path) -> None:
    models = load_models(params_file)

    assert list(models) == ["zero", "historical_mean", "ridge", "lightgbm"]
    assert models["ridge"]().params == {"alpha": 1.0}
    assert models["lightgbm"]().params == {
        "n_estimators": 10,
        "learning_rate": 0.1,
        "num_leaves": 4,
    }
    for make_model in models.values():
        assert make_model() is not make_model()


def test_every_model_accepts_the_committed_hyperparameters() -> None:
    train = random_features(["AAA", "BBB"] * 300, seed=13)

    for make_model in load_models(Path(__file__).parents[1] / "params.yaml").values():
        model = make_model()
        model.fit(train, train[SIGNAL])
        assert np.isfinite(model.predict(train)).all()
