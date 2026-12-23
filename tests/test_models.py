import numpy as np
import pandas as pd
import pytest

from stock_prediction.evaluation import score
from stock_prediction.features import FEATURES
from stock_prediction.models import BASELINES, HistoricalMean, LinearModel, ZeroReturn


def random_features(symbols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(symbols)
    values = rng.normal(0, 1, (n, len(FEATURES))) * rng.uniform(0.01, 100, len(FEATURES))
    frame = pd.DataFrame(values, columns=list(FEATURES))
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
    weights = np.random.default_rng(2).normal(0, 1, len(FEATURES))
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


@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_is_a_fresh_instance(name: str) -> None:
    assert BASELINES[name]() is not BASELINES[name]()
