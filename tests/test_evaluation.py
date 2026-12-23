import itertools
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.stats import spearmanr

from stock_prediction.evaluation import (
    FIRST_TEST,
    HOLDOUT_START,
    score,
    walk_forward,
    walk_forward_folds,
)
from stock_prediction.features import FEATURES
from stock_prediction.models import BASELINES
from stock_prediction.target import HORIZON

SESSIONS = pd.bdate_range("2016-01-04", "2026-06-30")
SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
NAMES = [f"{year}H{half}" for year in range(2018, 2026) for half in (1, 2)]


def synthetic_data() -> pd.DataFrame:
    """Random features on every session, and a target with a weak signal in ret_5."""
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([SYMBOLS, SESSIONS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    data = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    data["target"] = 0.01 * data["ret_5"] + rng.normal(0, 0.03, len(data))
    return data


def test_folds_are_calendar_half_years_with_a_gap_before_each_test_window() -> None:
    folds = walk_forward_folds(SESSIONS)

    assert [fold.name for fold in folds] == NAMES
    assert folds[0].test.equals(
        SESSIONS[(SESSIONS >= FIRST_TEST) & (SESSIONS < pd.Timestamp("2018-07-01"))]
    )
    for fold in folds:
        assert fold.train[0] == SESSIONS[0]
        assert fold.train.max() < fold.test.min()
        between = (SESSIONS > fold.train.max()) & (SESSIONS < fold.test.min())
        assert between.sum() == HORIZON
    for earlier, later in itertools.pairwise(folds):
        assert len(later.train) > len(earlier.train)
        assert earlier.train.isin(later.train).all()
        assert earlier.test.max() < later.test.min()


def test_folds_use_no_session_or_target_from_the_holdout() -> None:
    folds = walk_forward_folds(SESSIONS)
    tested = folds[0].test.append([fold.test for fold in folds[1:]])

    before_holdout = SESSIONS[(SESSIONS >= FIRST_TEST) & (SESSIONS < HOLDOUT_START)]
    assert tested.equals(before_holdout[:-HORIZON])
    assert all(fold.train.max() < HOLDOUT_START for fold in folds)
    # the target of a session ends HORIZON sessions later
    last = int(SESSIONS.searchsorted(tested.max()))
    assert SESSIONS[last + HORIZON] < HOLDOUT_START <= SESSIONS[last + HORIZON + 1]


def test_half_years_without_test_or_training_sessions_are_skipped() -> None:
    missing_2020h1 = (SESSIONS >= pd.Timestamp("2020-01-01")) & (
        SESSIONS < pd.Timestamp("2020-07-01")
    )
    sessions = SESSIONS[(SESSIONS >= pd.Timestamp("2018-03-01")) & ~missing_2020h1]

    names = [fold.name for fold in walk_forward_folds(sessions)]

    assert names == [name for name in NAMES if name not in ("2018H1", "2020H1")]


def test_folds_stay_the_same_when_new_data_arrives() -> None:
    short = walk_forward_folds(SESSIONS[SESSIONS < pd.Timestamp("2023-03-01")])
    full = walk_forward_folds(SESSIONS)

    assert short[-1].name == "2023H1"
    for old, new in zip(short[:-1], full, strict=False):
        assert old.name == new.name
        assert old.train.equals(new.train)
        assert old.test.equals(new.test)


def test_walk_forward_predicts_every_test_row_with_every_model() -> None:
    data = synthetic_data()
    tested = data[(data["date"] >= FIRST_TEST) & (data["date"] < HOLDOUT_START)]
    tested = tested[tested["date"] < tested["date"].unique()[-HORIZON]]

    predictions = walk_forward(data, BASELINES)

    columns = ["model", "fold", "symbol", "date", "prediction", "target"]
    assert list(predictions.columns) == columns
    assert predictions.index.equals(pd.RangeIndex(len(predictions)))
    assert list(predictions["model"].unique()) == list(BASELINES)
    for name in BASELINES:
        rows = predictions[predictions["model"] == name][["symbol", "date", "target"]]
        pd.testing.assert_frame_equal(
            rows.sort_values(["symbol", "date"], ignore_index=True),
            tested[["symbol", "date", "target"]].sort_values(["symbol", "date"], ignore_index=True),
        )


def test_no_future_value_changes_a_prediction() -> None:
    data = synthetic_data()
    fold = next(f for f in walk_forward_folds(SESSIONS) if f.name == "2021H2")
    # taken from the calendar, not from the fold under test: the last target known before the
    # test window ends on the session before it
    last_known = SESSIONS[int(SESSIONS.searchsorted(fold.test.min())) - HORIZON - 1]
    later = data["date"] > last_known
    # the features of the test rows are model input; nothing else after training is
    not_input = later & ~data["date"].isin(fold.test)
    rng = np.random.default_rng(1)
    corrupted = data.copy()
    corrupted.loc[later, "target"] = rng.uniform(5, 50, later.sum())
    corrupted.loc[not_input, list(FEATURES)] = rng.uniform(
        100, 1000, (not_input.sum(), len(FEATURES))
    )
    models = {name: BASELINES[name] for name in ("ridge", "historical_mean")}

    expected, changed = walk_forward(data, models), walk_forward(corrupted, models)

    in_fold = expected["fold"] == fold.name
    assert in_fold.sum() == 2 * len(SYMBOLS) * len(fold.test)
    pd.testing.assert_frame_equal(
        changed[in_fold].drop(columns="target"),
        expected[in_fold].drop(columns="target"),
        check_exact=True,
    )
    after = expected["date"] > fold.test.max()
    assert (changed.loc[after, "prediction"] != expected.loc[after, "prediction"]).all()


class TargetBlind:
    """Fails if it is given the target to predict from."""

    params: Mapping[str, float] = {}
    created = 0

    def __init__(self) -> None:
        TargetBlind.created += 1

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        assert list(features.columns) == ["symbol", "date", *FEATURES]
        assert len(target) == len(features)

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        assert "target" not in features.columns
        assert list(features.columns) == ["symbol", "date", *FEATURES]
        return np.zeros(len(features))


def test_predict_never_sees_the_target() -> None:
    TargetBlind.created = 0

    predictions = walk_forward(synthetic_data(), {"blind": TargetBlind})

    assert (predictions["prediction"] == 0).all()
    assert TargetBlind.created == len(NAMES)


def tiny_predictions() -> pd.DataFrame:
    """Three dates: one with a tie in the predictions, one with a zero target, one constant."""
    days = ["2024-01-02"] * 3 + ["2024-01-03"] * 3 + ["2024-01-04"] * 2
    return pd.DataFrame(
        {
            "model": "m",
            "date": pd.to_datetime(days),
            "prediction": [0.1, 0.2, 0.2, -0.1, 0.1, 0.3, 0.1, 0.1],
            "target": [0.01, 0.03, 0.02, 0.0, -0.02, 0.04, 0.05, -0.05],
        }
    )


def test_score_hand_computed() -> None:
    scores = score(tiny_predictions(), ["model"])

    assert list(scores.columns) == ["model", "mae", "direction", "rank_ic"]
    assert scores.loc[0, "mae"] == pytest.approx(0.14)
    # 7 rows where both are nonzero, 2 of them with opposite signs
    assert scores.loc[0, "direction"] == pytest.approx(5 / 7)
    # first date sqrt(3)/2, second 0.5, third left out because all predictions are equal
    assert scores.loc[0, "rank_ic"] == pytest.approx(0.6830127019)


@pytest.mark.parametrize(
    ("sign", "rank_ic"),
    [(1, 1.0), (-1, -1.0)],
)
def test_score_perfect_and_reversed(sign: int, rank_ic: float) -> None:
    predictions = tiny_predictions()
    predictions["prediction"] = sign * predictions["target"]

    scores = score(predictions, ["model"])

    assert scores.loc[0, "rank_ic"] == pytest.approx(rank_ic)
    if sign == 1:
        assert scores.loc[0, "mae"] == 0.0
        assert scores.loc[0, "direction"] == 1.0


def test_score_constant_and_zero_predictions() -> None:
    predictions = tiny_predictions()
    constant = predictions.assign(model="constant", prediction=0.1)
    zero = predictions.assign(model="zero", prediction=0.0)

    scores = score(pd.concat([constant, zero], ignore_index=True), ["model"])

    assert scores["model"].tolist() == ["constant", "zero"]
    assert scores["rank_ic"].isna().all()
    assert scores.loc[0, "direction"] == pytest.approx(5 / 7)
    assert scores["direction"].isna().tolist() == [False, True]


def test_score_keeps_the_order_of_first_appearance() -> None:
    tiny = tiny_predictions()
    predictions = pd.concat(
        [
            tiny.assign(model="zero", fold="2019H1"),
            tiny.assign(model="ridge", fold="2018H2"),
            tiny.assign(model="ridge", fold="2018H1"),
        ],
        ignore_index=True,
    )

    by_model = score(predictions, ["model"])
    by_fold = score(predictions, ["model", "fold"])

    assert by_model["model"].tolist() == ["zero", "ridge"]
    assert list(zip(by_fold["model"], by_fold["fold"], strict=True)) == [
        ("zero", "2019H1"),
        ("ridge", "2018H2"),
        ("ridge", "2018H1"),
    ]
    np.testing.assert_allclose(by_fold["rank_ic"], 0.6830127019)


def test_rank_ic_matches_scipy_with_ties() -> None:
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2024-01-01", periods=50)
    predictions = pd.DataFrame(
        {
            "model": "m",
            "date": np.repeat(days, 5),
            "prediction": rng.integers(0, 3, 250).astype("float64"),
            "target": rng.integers(-2, 3, 250) / 100,
        }
    )
    predictions.loc[:4, "prediction"] = 1.0
    daily = [
        spearmanr(day["prediction"], day["target"]).statistic
        for _, day in predictions.groupby("date")
        if day["prediction"].std() > 0 and day["target"].std() > 0
    ]

    assert 0 < len(daily) < len(days)
    assert score(predictions, ["model"]).loc[0, "rank_ic"] == pytest.approx(np.mean(daily))
