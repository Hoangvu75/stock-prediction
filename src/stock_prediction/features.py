"""Features known after the close of session T, for predicting the return that follows.

The same code runs in training, in the daily batch job and in the API, so a feature for T uses
only sessions up to and including T, at most LOOKBACK of them.

Every feature is a ratio or otherwise independent of the price level and of the volume level:
adjusted prices are rescaled retroactively after every dividend, so a raw price would mean
something different on every download.
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa

from stock_prediction.data.calendar import on_session_grid

# ret_60 compares T with the close 60 sessions earlier
LOOKBACK = 61
# What a new version learns from
FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    "volatility_20",
    "range_20",
    "close_to_ma_20",
    "close_to_ma_60",
    "close_to_smooth_5",
    "rsi_14",
    "volume_ratio_20",
    "market_ret_1",
    "market_ret_5",
    "market_ret_20",
    "excess_ret_5",
    "excess_ret_20",
    "day_of_week",
    "month",
)
# Still computed, but new versions do not learn from them: a version in use was trained with them.
# To drop a feature, move its name here. Delete it once no version needs it,
# not even for a rollback.
RETIRED: tuple[str, ...] = ()
COMPUTED: tuple[str, ...] = (*FEATURES, *RETIRED)


def features_schema() -> pa.DataFrameSchema:
    """Schema for the output of build_features."""
    # One Check object per column: pandera stores the column on it.
    bounds = {
        "rsi_14": pa.Check.in_range(0, 100),
        "volatility_20": pa.Check.ge(0),
        "range_20": pa.Check.ge(0),
        "volume_ratio_20": pa.Check.ge(0),
    }
    features = {}
    for name in COMPUTED:
        checks = [pa.Check(lambda s: np.isfinite(s), name="finite")]
        if name in bounds:
            checks.append(bounds[name])
        features[name] = pa.Column("float64", checks)
    return pa.DataFrameSchema(
        {"symbol": pa.Column(str), "date": pa.Column("datetime64[us]"), **features},
        strict=True,
        ordered=True,
        coerce=False,
        unique=["symbol", "date"],
    )


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per symbol and session whose features are all known, sorted by symbol and date."""
    frame = on_session_grid(prices)
    symbol, close = frame["symbol"], frame["close"]

    def rolling_mean(values: pd.Series, n: int) -> pd.Series:
        return values.groupby(symbol).rolling(n).mean().droplevel(0)

    features = frame[["symbol", "date"]].copy()
    for n in (1, 5, 10, 20, 60):
        features[f"ret_{n}"] = close / close.groupby(symbol).shift(n) - 1
    ret_1 = features["ret_1"]
    features["volatility_20"] = ret_1.groupby(symbol).rolling(20).std().droplevel(0)
    features["range_20"] = rolling_mean((frame["high"] - frame["low"]) / close, 20)
    for n in (20, 60):
        features[f"close_to_ma_{n}"] = close / rolling_mean(close, n) - 1
    smooth = close.groupby(symbol).rolling(5, center=True).mean().droplevel(0)
    features["close_to_smooth_5"] = close / smooth - 1
    change = close.groupby(symbol).diff()
    gain = rolling_mean(change.clip(lower=0), 14)
    loss = rolling_mean((-change).clip(lower=0), 14)
    features["rsi_14"] = (100 * gain / (gain + loss)).mask(gain + loss == 0, 50.0)
    features["volume_ratio_20"] = frame["volume"] / rolling_mean(frame["volume"], 20)

    market_ret_1 = ret_1.groupby(frame["date"]).mean()
    growth = np.log1p(market_ret_1)
    market = pd.DataFrame(
        {
            "market_ret_1": market_ret_1,
            "market_ret_5": np.expm1(growth.rolling(5).sum()),
            "market_ret_20": np.expm1(growth.rolling(20).sum()),
        }
    )
    features = features.join(market, on="date")
    for n in (5, 20):
        features[f"excess_ret_{n}"] = features[f"ret_{n}"] - features[f"market_ret_{n}"]
    features["day_of_week"] = frame["date"].dt.day_of_week.astype("float64")
    features["month"] = frame["date"].dt.month.astype("float64")
    features = features[["symbol", "date", *COMPUTED]].dropna(ignore_index=True)
    return features_schema().validate(features, lazy=True)
