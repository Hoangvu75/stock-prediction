from datetime import date

import numpy as np
import pandas as pd
import pytest

from stock_prediction.data.validate import InvalidPricesError, repair_ohlc, validate_prices
from stock_prediction.listings import Exchange, Listing

SYMBOLS = ["AAA", "BBB"]
DAYS = pd.date_range("2026-01-05", periods=6)
# BBB trades on HNX until 01-07; 01-08 is its first HOSE session
LISTINGS = {"BBB": Listing(Exchange.HNX, date(2026, 1, 8))}
FLAT = [100.0] * len(DAYS)


def prices(aaa: list[float] = FLAT, bbb: list[float] = FLAT) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {
                "symbol": symbol,
                "date": DAYS,
                **{column: closes for column in ("open", "high", "low", "close")},
                "volume": 100,
            }
        )
        for symbol, closes in {"AAA": aaa, "BBB": bbb}.items()
    ]
    return pd.concat(frames, ignore_index=True)


def row(frame: pd.DataFrame, symbol: str, day: str) -> pd.Series:
    return (frame["symbol"] == symbol) & (frame["date"] == pd.Timestamp(day))


def report(frame: pd.DataFrame, symbols: list[str] = SYMBOLS) -> str:
    with pytest.raises(InvalidPricesError) as error:
        validate_prices(frame, symbols, LISTINGS)
    return str(error.value)


def failed_checks(frame: pd.DataFrame, symbols: list[str] = SYMBOLS) -> set[str]:
    headers = [line for line in report(frame, symbols).splitlines()[1:] if not line[0].isspace()]
    return {header.rsplit(": ", 1)[0] for header in headers}


def test_clean_prices_pass_unchanged() -> None:
    frame = prices()

    pd.testing.assert_frame_equal(validate_prices(frame, SYMBOLS, LISTINGS), frame)


def test_high_below_close_fails_ohlc_order() -> None:
    frame = prices()
    frame.loc[row(frame, "AAA", "2026-01-06"), "high"] = 99.0

    assert failed_checks(frame) == {"ohlc_order"}
    assert "AAA 2026-01-06" in report(frame)


def test_nine_percent_move_fails_on_hose() -> None:
    frame = prices(aaa=[100.0, 109.0, 109.0, 109.0, 109.0, 109.0])

    assert failed_checks(frame) == {"daily_limit"}
    assert "AAA 2026-01-06" in report(frame)


def test_nine_percent_move_passes_on_hnx_before_the_move() -> None:
    validate_prices(prices(bbb=[100.0, 109.0, 109.0, 109.0, 109.0, 109.0]), SYMBOLS, LISTINGS)


def test_fifteen_percent_move_passes_only_on_the_first_hose_session() -> None:
    validate_prices(prices(bbb=[100.0, 100.0, 100.0, 115.0, 115.0, 115.0]), SYMBOLS, LISTINGS)

    frame = prices(bbb=[100.0, 100.0, 100.0, 100.0, 115.0, 115.0])
    assert failed_checks(frame) == {"daily_limit"}
    assert "BBB 2026-01-09" in report(frame)


def test_row_order_does_not_change_the_result() -> None:
    # The 15% move is only allowed if the checks know 01-08 is BBB's first HOSE session
    good = prices(bbb=[100.0, 100.0, 100.0, 115.0, 115.0, 115.0])
    bad = prices(aaa=[100.0, 109.0, 109.0, 109.0, 109.0, 109.0])

    shuffled = good.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(validate_prices(shuffled, SYMBOLS, LISTINGS), shuffled)
    assert report(bad.sample(frac=1, random_state=0)) == report(bad)


def test_symbols_must_match_the_universe() -> None:
    message = report(prices(), symbols=["AAA", "CCC"])

    assert failed_checks(prices(), symbols=["AAA", "CCC"]) == {"all_symbols_present"}
    assert "missing: CCC" in message
    assert "unexpected: BBB" in message


def test_missing_session_on_hose_fails() -> None:
    frame = prices().loc[lambda df: ~row(df, "AAA", "2026-01-07")]

    assert failed_checks(frame) == {"no_missing_sessions"}
    assert "AAA 2026-01-07" in report(frame)


def test_missing_session_before_the_move_to_hose_passes() -> None:
    validate_prices(prices().loc[lambda df: ~row(df, "BBB", "2026-01-06")], SYMBOLS, LISTINGS)


@pytest.mark.parametrize(
    ("column", "value", "check"),
    [
        ("close", -1.0, "close: greater_than(0)"),
        ("close", np.nan, "close: not_nullable"),
        ("volume", -1, "volume: greater_than_or_equal_to(0)"),
    ],
)
def test_bad_values_are_caught(column: str, value: float, check: str) -> None:
    frame = prices()
    frame.loc[row(frame, "AAA", "2026-01-06"), column] = value

    assert check in failed_checks(frame)


def test_duplicate_rows_are_caught() -> None:
    frame = prices()

    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    assert failed_checks(duplicated) == {"multiple_fields_uniqueness"}


def test_structural_problems_are_reported_readably() -> None:
    frame = prices().astype({"close": "float32"}).drop(columns="volume").assign(extra=1)

    message = report(frame)

    assert "close: dtype('float64'): float32" in message
    assert "column_in_dataframe: volume" in message
    assert "column_in_schema: extra" in message


def test_all_problems_are_reported_at_once() -> None:
    frame = prices().loc[lambda df: ~row(df, "AAA", "2026-01-07")]
    frame.loc[row(frame, "BBB", "2026-01-06"), "low"] = 101.0

    assert failed_checks(frame) == {"ohlc_order", "no_missing_sessions"}


def test_repair_widens_high_and_low_only() -> None:
    frame = prices()
    frame.loc[0, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 102.0]
    frame.loc[1, ["open", "high", "low", "close"]] = [100.0, 101.0, 100.5, 101.0]
    original = frame.copy()

    repaired, changed = repair_ohlc(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert changed.tolist() == [True, True] + [False] * (len(frame) - 2)
    assert repaired.loc[0, "high"] == 102.0
    assert repaired.loc[1, "low"] == 100.0
    unchanged = ["symbol", "date", "open", "close", "volume"]
    pd.testing.assert_frame_equal(repaired[unchanged], original[unchanged])
    validate_prices(repaired, SYMBOLS, LISTINGS)
