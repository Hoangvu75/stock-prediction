"""Trading sessions, derived from the prices themselves."""

import pandas as pd


def trading_sessions(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Sorted dates on which at least half of the symbols listed so far have a row.

    The VN-Index series cannot serve as the calendar because it misses real sessions. A date
    with only a few rows is not a session either: on 2018-01-23 and 24 HOSE was closed while
    the other exchanges traded.
    """
    present = prices.groupby("date")["symbol"].nunique()
    first_days = prices.groupby("symbol")["date"].min().sort_values()
    listed = first_days.searchsorted(present.index, side="right")
    return pd.DatetimeIndex(present.index[present.to_numpy() >= listed / 2])


def on_session_grid(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per symbol and trading session, empty where the symbol did not trade.

    So "n rows earlier" always means "n sessions earlier", even across a suspension such as the
    one before a stock moves to another exchange. Sorted by symbol and date.
    """
    grid = pd.MultiIndex.from_product(
        [sorted(prices["symbol"].unique()), trading_sessions(prices)], names=["symbol", "date"]
    )
    return prices.set_index(["symbol", "date"]).reindex(grid).reset_index()
