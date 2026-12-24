"""Walk-forward evaluation: train on the past, test on the next half-year, never see the holdout.

The sessions fall into three periods. Hyperparameters are chosen on [FIRST_TUNING, FIRST_TEST),
models are compared on [FIRST_TEST, HOLDOUT_START), and the holdout is reserved for one final
check after model selection. A period never uses a row dated in a later one, nor a target that
ends there.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stock_prediction.features import FEATURES
from stock_prediction.models import Model
from stock_prediction.target import HORIZON

FIRST_TUNING = pd.Timestamp("2018-01-01")
FIRST_TEST = pd.Timestamp("2022-01-01")
HOLDOUT_START = pd.Timestamp("2026-01-01")
HOLDOUT_END = pd.Timestamp("2027-01-01")


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


def usable_sessions(
    sessions: pd.DatetimeIndex, end: pd.Timestamp = HOLDOUT_START
) -> pd.DatetimeIndex:
    """Sorted sessions whose target ends before `end`."""
    before = sessions.sort_values()
    before = before[before < end]
    return before[: max(len(before) - HORIZON, 0)]


def walk_forward_folds(
    sessions: pd.DatetimeIndex,
    start: pd.Timestamp = FIRST_TEST,
    end: pd.Timestamp = HOLDOUT_START,
) -> list[Fold]:
    """One fold per calendar half-year in [start, end).

    Calendar half-years, so that folds stay the same when new data arrives. The last HORIZON
    sessions before each test window are left out of training because their targets end inside
    it; the last HORIZON sessions before `end` are left out entirely, so that tuning folds never
    contain a target that reaches into the test period.
    """
    usable = usable_sessions(sessions, end)
    folds = []
    for window in pd.date_range(start, end, freq="6MS", inclusive="left"):
        first = usable.searchsorted(window)
        last = usable.searchsorted(window + pd.DateOffset(months=6))
        if first == last or first <= HORIZON:
            continue
        name = f"{window.year}H{1 if window.month < 7 else 2}"
        folds.append(Fold(name, usable[: first - HORIZON], usable[first:last]))
    return folds


def predict_fold(
    data: pd.DataFrame, fold: Fold, name: str, make_model: Callable[[], Model]
) -> pd.DataFrame:
    """Predictions for the fold's test rows, by a fresh model fitted on its train rows."""
    columns = ["symbol", "date", *FEATURES]
    train = data[data["date"].isin(fold.train)]
    test = data[data["date"].isin(fold.test)]
    model = make_model()
    model.fit(train[columns], train["target"])
    return pd.DataFrame(
        {
            "model": name,
            "fold": fold.name,
            "symbol": test["symbol"].to_numpy(),
            "date": test["date"].to_numpy(),
            "prediction": model.predict(test[columns]),
            "target": test["target"].to_numpy(),
        }
    )


def walk_forward(
    data: pd.DataFrame,
    models: Mapping[str, Callable[[], Model]],
    start: pd.Timestamp = FIRST_TEST,
    end: pd.Timestamp = HOLDOUT_START,
) -> pd.DataFrame:
    """Predictions of every model on every fold in [start, end), by a model fitted on its past."""
    folds = walk_forward_folds(pd.DatetimeIndex(data["date"].unique()), start, end)
    results = [
        predict_fold(data, fold, name, make_model)
        for name, make_model in models.items()
        for fold in folds
    ]
    return pd.concat(results, ignore_index=True)


def score(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean absolute error, direction accuracy and mean daily rank IC per group."""
    prediction, target = predictions["prediction"], predictions["target"]
    groups = [predictions[column] for column in by]
    sign, target_sign = np.sign(prediction), np.sign(target)
    hit = (sign == target_sign).astype("float64").where((sign != 0) & (target_sign != 0))

    by_date = [*groups, predictions["date"]]
    ranks = pd.DataFrame(
        {
            "x": prediction.groupby(by_date).rank(method="average"),
            "y": target.groupby(by_date).rank(method="average"),
        }
    )
    centred = ranks - ranks.groupby(by_date).transform("mean")
    sums = (
        centred.assign(xy=centred["x"] * centred["y"], xx=centred["x"] ** 2, yy=centred["y"] ** 2)
        .groupby(by_date, sort=False)[["xy", "xx", "yy"]]
        .sum()
    )
    # Equal predictions rank nothing and score 0. Leaving such dates out would let a model raise its
    # mean by staying silent on most of them. Without a ranking in the targets there is no score.
    spread = sums["xx"] * sums["yy"]
    daily_ic = sums["xy"] / np.sqrt(spread.where(spread > 0))
    daily_ic = daily_ic.mask((sums["xx"] == 0) & (sums["yy"] > 0), 0.0).rename("rank_ic")

    scores = pd.DataFrame(
        {
            "mae": (prediction - target).abs().groupby(groups, sort=False).mean(),
            "direction": hit.groupby(groups, sort=False).mean(),
        }
    )
    scores["rank_ic"] = daily_ic.groupby(level=list(range(len(by))), sort=False).mean()
    return scores.reset_index()
