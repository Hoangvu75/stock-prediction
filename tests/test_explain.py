from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from stock_prediction import explain, registry
from stock_prediction.features import FEATURES
from stock_prediction.models import LinearModel
from tests.conftest import UNKNOWN, register_lightgbm


def register(data: pd.DataFrame, model: str) -> int:
    if model == "lightgbm":
        return register_lightgbm(data)
    return registry.train_and_register(data, [], "ridge", partial(LinearModel, alpha=1.0))


@pytest.mark.parametrize("model", ["lightgbm", "ridge"])
@pytest.mark.usefixtures("code_state")
def test_the_parts_add_up_to_the_prediction_of_the_model(data: pd.DataFrame, model: str) -> None:
    # The same for every row, so the model cannot use it
    constant = FEATURES[1]
    data = data.assign(**{constant: 6})
    version = register(data, model)
    session = data[data["date"] == data["date"].max()]
    # in another order than the model learned them
    features = session[["symbol", "date", *reversed(FEATURES)]]

    shares = explain.contributions(version, features)

    assert list(shares.columns) == ["average", *FEATURES, "prediction"]
    assert shares.index.equals(features.index)
    own = registry.predict_with(version, session)["prediction"]
    np.testing.assert_allclose(shares["prediction"], own, rtol=0, atol=1e-12)
    parts = shares.drop(columns="prediction").sum(axis=1)
    np.testing.assert_allclose(parts, shares["prediction"], rtol=0, atol=1e-9)
    assert (shares[constant] == 0).all()
    assert (shares["average"] == shares["average"].iloc[0]).all()
    assert shares.loc[:, list(FEATURES)].abs().to_numpy().max() > 0


@pytest.mark.usefixtures("code_state")
def test_an_extra_column_does_not_change_the_parts(data: pd.DataFrame) -> None:
    version = register(data, "lightgbm")
    session = data[data["date"] == data["date"].max()]

    shares = explain.contributions(version, session)
    extra = explain.contributions(version, session.assign(**{UNKNOWN: 0.1}))

    pd.testing.assert_frame_equal(extra, shares)


@pytest.mark.usefixtures("code_state")
def test_a_missing_column_raises_the_same_error(data: pd.DataFrame) -> None:
    version = register(data, "lightgbm")
    session = data[data["date"] == data["date"].max()].drop(columns=FEATURES[1])

    with pytest.raises(registry.MissingFeaturesError) as error:
        explain.contributions(version, session)

    assert str(error.value) == (
        f"version {version} needs {FEATURES[1]}, which the features do not have"
    )


@pytest.mark.usefixtures("code_state")
def test_parts_that_miss_the_prediction_are_refused(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = register(data, "ridge")
    predict = Ridge.predict
    monkeypatch.setattr(Ridge, "predict", lambda self, values: predict(self, values) + 1e-6)

    with pytest.raises(ValueError, match="miss its predictions by up to 1e-06"):
        explain.contributions(version, data.head())


def session() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four stocks with three features; BBB and CCC predict the same."""
    index = [10, 11, 12, 13]
    features = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC", "DDD"],
            "date": pd.Timestamp("2026-12-28"),
            "ret_5": [-0.16431, 0.02, 0.05, 0.3],
            "ret_60": [-0.41537, 0.1, -0.2, -0.05],
            "month": 12.0,
        },
        index=index,
    )
    shares = pd.DataFrame(
        {
            "average": 0.0036,
            "ret_5": [0.0116, -0.0020, 0.0020, -0.0100],
            "ret_60": [0.0188, 0.0024, -0.0016, -0.0040],
            "month": 0.0,
            "prediction": [0.034, 0.004, 0.004, -0.0104],
        },
        index=index,
    )
    return features, shares


def test_report_shows_the_largest_effects_and_sums_up_the_rest() -> None:
    features, shares = session()

    text = explain.report("CCC", features, shares, 8, top=1)

    # tied with BBB, so both share the better rank
    assert text == (
        "CCC on 2026-12-28, version 8: +0.40%, rank 2 of 4\n"
        "\n"
        "                   value   effect   all stocks\n"
        "average                    +0.36%       +0.36%\n"
        "ret_5               0.05   +0.20%       +0.04%\n"
        "2 other features           -0.16%       +0.39%\n"
        "prediction                 +0.40%       +0.79%"
    )
    assert "rank 2 of 4" in explain.report("BBB", features, shares, 8, top=1)
    assert "rank 4 of 4" in explain.report("DDD", features, shares, 8, top=1)
    assert "1 other feature " in explain.report("CCC", features, shares, 8, top=2)


def test_report_with_more_lines_than_features_has_no_rest() -> None:
    features, shares = session()

    text = explain.report("AAA", features, shares, 8, top=5)

    assert text == (
        "AAA on 2026-12-28, version 8: +3.40%, rank 1 of 4\n"
        "\n"
        "               value   effect   all stocks\n"
        "average                +0.36%       +0.36%\n"
        "ret_60       -0.4154   +1.88%       +0.39%\n"
        "ret_5        -0.1643   +1.16%       +0.04%\n"
        "month             12   +0.00%       +0.00%\n"
        "prediction             +3.40%       +0.79%"
    )
