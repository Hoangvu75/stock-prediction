"""The prediction target, kept apart so that code which only predicts never imports it."""

import pandas as pd

from stock_prediction.data.calendar import on_session_grid

HORIZON = 5


def build_target(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Return from the close of each session to the close `horizon` sessions later.

    Sessions whose future close is not known have no row. Sorted by symbol and date.
    """
    frame = on_session_grid(prices)
    close = frame["close"]
    target = frame[["symbol", "date"]].assign(
        target=close.groupby(frame["symbol"]).shift(-horizon) / close - 1
    )
    return target.dropna(ignore_index=True)
