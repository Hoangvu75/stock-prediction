import pandas as pd

from stock_prediction.data.calendar import trading_sessions


def rows(days_by_symbol: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(symbol, day) for symbol, days in days_by_symbol.items() for day in days],
        columns=["symbol", "date"],
    ).astype({"date": "datetime64[us]"})


def test_day_when_few_symbols_traded_is_not_a_session() -> None:
    """Like 2018-01-23, when HOSE was closed but a stock still traded on another exchange."""
    days = ["2026-01-05", "2026-01-06", "2026-01-08"]
    prices = rows({"AAA": days, "BBB": days, "CCC": days, "DDD": [*days, "2026-01-07"]})

    assert list(trading_sessions(prices)) == list(pd.to_datetime(days))


def test_symbols_not_listed_yet_do_not_count() -> None:
    prices = rows({"AAA": ["2026-01-05", "2026-01-06"], "BBB": ["2026-01-06"]})

    assert list(trading_sessions(prices)) == list(pd.to_datetime(["2026-01-05", "2026-01-06"]))


def test_one_missing_row_does_not_remove_a_session() -> None:
    prices = rows({"AAA": ["2026-01-06", "2026-01-05"], "BBB": ["2026-01-05"]})

    assert list(trading_sessions(prices)) == list(pd.to_datetime(["2026-01-05", "2026-01-06"]))
