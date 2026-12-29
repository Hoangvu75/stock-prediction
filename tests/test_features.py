import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from stock_prediction import features as features_module
from stock_prediction.data.calendar import trading_sessions
from stock_prediction.data.sources import OHLC
from stock_prediction.features import (
    COMPUTED,
    FEATURES,
    LOOKBACK,
    RETIRED,
    build_features,
    features_schema,
)

SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
DAYS = pd.bdate_range("2026-01-05", periods=160)
# DDD starts trading on DAYS[40], so its first complete row is DAYS[100]
LATE_LISTING = 40


def synthetic_prices() -> pd.DataFrame:
    """Seeded random walks with consistent OHLC and lognormal volumes."""
    rng = np.random.default_rng(0)
    frames = []
    for i, symbol in enumerate(SYMBOLS):
        days = DAYS[LATE_LISTING:] if symbol == "DDD" else DAYS
        n = len(days)
        moves = rng.normal(0.0005, 0.02, n).clip(-0.069, 0.069)
        close = 20.0 * (i + 1) * np.cumprod(1 + moves)
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.005, n))
        frames.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "date": days,
                    "open": open_,
                    "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n)),
                    "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n)),
                    "close": close,
                    "volume": rng.lognormal(13, 0.5, n).astype("int64"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def on_or_before(features: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    return features[features["date"] <= day].reset_index(drop=True)


CUTS = [65, 99, 100, 101, 130]


@pytest.mark.parametrize("cut", CUTS)
def test_later_rows_change_no_earlier_feature(cut: int) -> None:
    prices = synthetic_prices()
    day = DAYS[cut]

    truncated = build_features(prices[prices["date"] <= day])

    assert len(truncated) > 0
    pd.testing.assert_frame_equal(
        truncated.drop(columns="usual_ret_1"),
        on_or_before(build_features(prices), day).drop(columns="usual_ret_1"),
        check_exact=True,
    )


@pytest.mark.parametrize("cut", CUTS)
def test_later_values_change_no_earlier_feature(cut: int) -> None:
    prices = synthetic_prices()
    day = DAYS[cut]
    after = prices["date"] > day
    factor = np.random.default_rng(1).uniform(0.2, 5.0, after.sum())
    corrupted = prices.copy()
    corrupted.loc[after, OHLC] = corrupted.loc[after, OHLC].mul(factor, axis=0)
    corrupted.loc[after, "volume"] = (corrupted.loc[after, "volume"] * factor * 10).astype("int64")

    full, changed = build_features(prices), build_features(corrupted)

    assert not changed.equals(full)
    pd.testing.assert_frame_equal(
        on_or_before(changed, day).drop(columns="usual_ret_1"),
        on_or_before(full, day).drop(columns="usual_ret_1"),
        check_exact=True,
    )


def test_lookback_sessions_are_exactly_enough() -> None:
    prices = synthetic_prices()
    sessions = trading_sessions(prices)

    def last_day(sessions_kept: int) -> pd.DataFrame:
        features = build_features(prices[prices["date"] >= sessions[-sessions_kept]])
        return features[features["date"] == sessions[-1]].reset_index(drop=True)

    expected = last_day(len(sessions))
    assert len(expected) == len(SYMBOLS)
    pd.testing.assert_frame_equal(
        last_day(LOOKBACK).drop(columns="usual_ret_1"),
        expected.drop(columns="usual_ret_1"),
        rtol=1e-9,
    )
    assert last_day(LOOKBACK - 1).empty


def test_suspended_stock_has_no_row_until_its_lookback_is_complete() -> None:
    prices = synthetic_prices()
    expected = build_features(prices).loc[lambda df: df["symbol"] == "AAA"]
    suspended = (prices["symbol"] == "AAA") & prices["date"].isin(DAYS[70:73])

    features = build_features(prices[~suspended]).loc[lambda df: df["symbol"] == "AAA"]

    complete_again = DAYS[73 + LOOKBACK - 1]
    assert features["date"].tolist() == [*DAYS[60:70], *DAYS[DAYS >= complete_again]]
    pd.testing.assert_frame_equal(
        features[features["date"] >= complete_again]
        .reset_index(drop=True)
        .drop(columns="usual_ret_1"),
        expected[expected["date"] >= complete_again]
        .reset_index(drop=True)
        .drop(columns="usual_ret_1"),
        rtol=1e-9,
    )


def test_price_and_volume_levels_change_no_feature() -> None:
    prices = synthetic_prices()
    scaled = prices.copy()
    bbb = scaled["symbol"] == "BBB"
    scaled.loc[bbb, OHLC] *= 0.37
    scaled.loc[bbb, "volume"] *= 3

    pd.testing.assert_frame_equal(build_features(scaled), build_features(prices), rtol=1e-9)


def flat_prices(symbol: str, closes: list[float], volumes: list[int]) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-05", periods=len(closes))
    ohlc = {column: closes for column in OHLC}
    return pd.DataFrame({"symbol": symbol, "date": days, **ohlc, "volume": volumes})


def test_hand_computed_values() -> None:
    # Last 14 moves of AAA: seven gains of 2 and seven losses of 1
    aaa = [100.0] * 47 + [102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107]
    # BBB moves early, then not at all during the last 21 sessions
    bbb = [50.0, 51.0] * 20 + [50.0] * 21
    prices = pd.concat(
        [
            flat_prices("AAA", aaa, [1000] * 60 + [3000]),
            flat_prices("BBB", bbb, [500] * 61),
        ],
        ignore_index=True,
    )

    features = build_features(prices).set_index("symbol")

    assert len(aaa) == LOOKBACK
    assert len(features) == 2
    assert features.loc["AAA", "ret_5"] == pytest.approx(107 / 106 - 1)
    assert features.loc["BBB", "ret_5"] == 0.0
    assert features.loc["AAA", "rsi_14"] == pytest.approx(100 * 14 / (14 + 7))
    assert features.loc["BBB", "rsi_14"] == 50.0
    assert features.loc["AAA", "volume_ratio_20"] == pytest.approx(3000 / ((19 * 1000 + 3000) / 20))
    assert features.loc["BBB", "volume_ratio_20"] == 1.0
    assert features.loc["AAA", "market_ret_1"] == pytest.approx((107 / 108 - 1 + 0) / 2)


def test_output_ignores_row_order_and_sessions_with_one_stock() -> None:
    prices = synthetic_prices()
    original = prices.copy()
    expected = build_features(prices)

    pd.testing.assert_frame_equal(prices, original)
    assert list(expected.columns) == ["symbol", "date", *COMPUTED]
    assert expected.index.equals(pd.RangeIndex(len(expected)))
    assert expected.equals(expected.sort_values(["symbol", "date"], ignore_index=True))
    shuffled = prices.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(build_features(shuffled), expected, check_exact=True)
    # Only AAA trades on Saturday 2026-03-07, at a very different price
    saturday = prices[(prices["symbol"] == "AAA") & (prices["date"] == "2026-03-06")].copy()
    saturday["date"] += pd.Timedelta(days=1)
    saturday[OHLC] *= 1.5
    with_saturday = pd.concat([prices, saturday], ignore_index=True)
    pd.testing.assert_frame_equal(build_features(with_saturday), expected, check_exact=True)


def test_schema_rejects_impossible_values() -> None:
    features = build_features(synthetic_prices())
    features.loc[0, "rsi_14"] = 101.0
    features.loc[1, "volatility_20"] = np.inf

    with pytest.raises(pa.errors.SchemaErrors) as error:
        features_schema().validate(features, lazy=True)

    assert set(error.value.failure_cases["column"]) == {"rsi_14", "volatility_20"}


def test_a_retired_feature_is_still_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    prices = synthetic_prices()
    before = build_features(prices)
    kept = tuple(name for name in FEATURES if name != "rsi_14")
    monkeypatch.setattr(features_module, "FEATURES", kept)
    monkeypatch.setattr(features_module, "COMPUTED", (*kept, "rsi_14"))

    after = build_features(prices)

    assert list(after.columns) == ["symbol", "date", *kept, "rsi_14"]
    pd.testing.assert_frame_equal(after[before.columns], before, check_exact=True)
    with pytest.raises(pa.errors.SchemaErrors):
        features_schema().validate(after.assign(rsi_14=101.0), lazy=True)


def test_no_feature_is_learned_and_retired() -> None:
    assert not set(FEATURES) & set(RETIRED)
    assert COMPUTED == (*FEATURES, *RETIRED)
