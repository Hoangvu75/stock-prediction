"""Walk-forward evaluation: train on the past, test on the next half-year, never see the holdout.

The holdout period is reserved for one final check after model selection, so no row dated on or
after HOLDOUT_START and no target that ends there is used here.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stock_prediction.features import FEATURES
from stock_prediction.models import Model
from stock_prediction.target import HORIZON

FIRST_TEST = pd.Timestamp("2018-01-01")
HOLDOUT_START = pd.Timestamp("2026-01-01")


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


def usable_sessions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Sorted sessions whose target ends before the holdout."""
    before = sessions.sort_values()
    before = before[before < HOLDOUT_START]
    return before[: max(len(before) - HORIZON, 0)]


def walk_forward_folds(sessions: pd.DatetimeIndex) -> list[Fold]:
    """One fold per calendar half-year from FIRST_TEST up to HOLDOUT_START.

    Calendar half-years, so that folds stay the same when new data arrives. The last HORIZON
    sessions before each test window are left out of training because their targets end inside
    it; the last HORIZON sessions before HOLDOUT_START are left out entirely.
    """
    usable = usable_sessions(sessions)
    folds = []
    for start in pd.date_range(FIRST_TEST, HOLDOUT_START, freq="6MS", inclusive="left"):
        end = start + pd.DateOffset(months=6)
        first, last = usable.searchsorted(start), usable.searchsorted(end)
        if first == last or first <= HORIZON:
            continue
        name = f"{start.year}H{1 if start.month < 7 else 2}"
        folds.append(Fold(name, usable[: first - HORIZON], usable[first:last]))
    return folds


def walk_forward(data: pd.DataFrame, models: Mapping[str, Callable[[], Model]]) -> pd.DataFrame:
    """Predictions of every model on every fold's test rows, by a model fitted on its train rows."""
    columns = ["symbol", "date", *FEATURES]
    folds = walk_forward_folds(pd.DatetimeIndex(data["date"].unique()))
    splits = [
        (fold.name, data[data["date"].isin(fold.train)], data[data["date"].isin(fold.test)])
        for fold in folds
    ]
    results = []
    for name, make_model in models.items():
        for fold_name, train, test in splits:
            model = make_model()
            model.fit(train[columns], train["target"])
            results.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "fold": fold_name,
                        "symbol": test["symbol"].to_numpy(),
                        "date": test["date"].to_numpy(),
                        "prediction": model.predict(test[columns]),
                        "target": test["target"].to_numpy(),
                    }
                )
            )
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
    # A constant ranking has no correlation: such dates are NaN and left out of the mean
    spread = sums["xx"] * sums["yy"]
    daily_ic = (sums["xy"] / np.sqrt(spread.where(spread > 0))).rename("rank_ic")

    scores = pd.DataFrame(
        {
            "mae": (prediction - target).abs().groupby(groups, sort=False).mean(),
            "direction": hit.groupby(groups, sort=False).mean(),
        }
    )
    scores["rank_ic"] = daily_ic.groupby(level=list(range(len(by))), sort=False).mean()
    return scores.reset_index()
