"""Rules that daily prices must follow before anything is built on them."""

from collections.abc import Collection, Mapping

import pandas as pd
import pandera.pandas as pa

from stock_prediction.data.calendar import trading_sessions
from stock_prediction.data.sources import OHLC
from stock_prediction.listings import Exchange, Listing

# Maximum close-to-close change. Official limits are HOSE 0.07 and HNX 0.10; the margin covers
# the rounding of adjusted prices. UPCOM's official 0.15 is measured from the previous day's
# average price, not its close, so the close can move further.
DAILY_LIMITS = {Exchange.HOSE: 0.075, Exchange.HNX: 0.105, Exchange.UPCOM: 0.20}
# The first HOSE session of a stock that moved from another exchange has an official limit of 0.20.
FIRST_HOSE_SESSION_LIMIT = 0.205
MAX_EXAMPLES = 5


class InvalidPricesError(Exception):
    """Prices broke at least one rule; the message lists every problem."""


def repair_ohlc(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Widen high and low to include open and close; also return which rows changed."""
    top = prices[["open", "close"]].max(axis=1, skipna=False)
    bottom = prices[["open", "close"]].min(axis=1, skipna=False)
    # Comparisons with NaN are False, so missing values stay missing for the schema to catch.
    high_too_low = prices["high"] < top
    low_too_high = prices["low"] > bottom
    repaired = prices.copy()
    repaired["high"] = prices["high"].where(~high_too_low, top)
    repaired["low"] = prices["low"].where(~low_too_high, bottom)
    return repaired, high_too_low | low_too_high


def _ohlc_order(prices: pd.DataFrame) -> pd.Series:
    low, high = prices["low"], prices["high"]
    return (
        (low <= prices["open"])
        & (low <= prices["close"])
        & (prices["open"] <= high)
        & (prices["close"] <= high)
    )


def _daily_limit(prices: pd.DataFrame, listings: Mapping[str, Listing]) -> pd.Series:
    ordered = prices.reset_index(drop=True).sort_values(["symbol", "date"], kind="stable")
    change = ordered.groupby("symbol")["close"].pct_change().abs()
    limit = pd.Series(DAILY_LIMITS[Exchange.HOSE], index=ordered.index)
    for symbol, listing in listings.items():
        rows = ordered["symbol"] == symbol
        before = rows & (ordered["date"] < pd.Timestamp(listing.hose_since))
        limit[before] = DAILY_LIMITS[listing.before]
        on_hose = ordered.index[rows & ~before]
        if len(on_hose):
            limit[on_hose[0]] = FIRST_HOSE_SESSION_LIMIT
    passed = change.isna() | (change <= limit)
    return pd.Series(passed.sort_index().to_numpy(), index=prices.index)


def _missing_sessions(prices: pd.DataFrame, listings: Mapping[str, Listing]) -> pd.DataFrame:
    """Sessions without a row, from a symbol's first row (or move to HOSE) to the last session.

    Before the move a stock may legitimately skip sessions: other exchanges are less liquid.
    """
    sessions = trading_sessions(prices)
    missing: list[tuple[str, pd.Timestamp]] = []
    for key, days in prices.groupby("symbol")["date"]:
        symbol = str(key)
        start = days.min()
        if symbol in listings:
            start = max(start, pd.Timestamp(listings[symbol].hose_since))
        gaps = sessions[sessions >= start].difference(pd.DatetimeIndex(days))
        missing.extend((symbol, day) for day in gaps)
    return pd.DataFrame(missing, columns=["symbol", "date"])


def build_schema(symbols: Collection[str], listings: Mapping[str, Listing]) -> pa.DataFrameSchema:
    """Schema for the prices of exactly `symbols`, as produced by ingest."""
    # One Column object per name: pandera stores the name on the object.
    prices = {name: pa.Column("float64", pa.Check.gt(0)) for name in OHLC}
    return pa.DataFrameSchema(
        {
            "symbol": pa.Column(str),
            "date": pa.Column("datetime64[us]"),
            **prices,
            "volume": pa.Column("int64", pa.Check.ge(0)),
        },
        checks=[
            pa.Check(_ohlc_order, name="ohlc_order"),
            pa.Check(lambda df: _daily_limit(df, listings), name="daily_limit"),
            pa.Check(
                lambda df: set(df["symbol"].unique()) == set(symbols), name="all_symbols_present"
            ),
            pa.Check(lambda df: _missing_sessions(df, listings).empty, name="no_missing_sessions"),
        ],
        strict=True,
        coerce=False,
        unique=["symbol", "date"],
    )


def _row_label(symbol: object, day: object) -> str:
    return f"{symbol} {day:%Y-%m-%d}" if isinstance(day, pd.Timestamp) else f"{symbol} {day}"


def _examples(rows: pd.DataFrame) -> list[str]:
    head = rows.head(MAX_EXAMPLES)
    if not {"symbol", "date"} <= set(head.columns):
        return [f"row {label}" for label in head.index]
    return [_row_label(s, d) for s, d in zip(head["symbol"], head["date"], strict=True)]


def _block(
    label: str,
    cases: pd.DataFrame,
    prices: pd.DataFrame,
    symbols: Collection[str],
    listings: Mapping[str, Listing],
) -> list[str]:
    # A check that raised reports the exception instead of False; show it as is.
    returned_false = cases["failure_case"].astype(str).eq("False").all()
    if label == "all_symbols_present" and returned_false:
        present = set(prices["symbol"])
        return [
            f"{label}: symbols differ from the universe",
            f"  missing: {', '.join(sorted(set(symbols) - present)) or '-'}",
            f"  unexpected: {', '.join(sorted(present - set(symbols))) or '-'}",
        ]
    if label == "no_missing_sessions" and returned_false:
        missing = _missing_sessions(prices, listings)
        return [f"{label}: {len(missing)} rows missing", *(f"  {e}" for e in _examples(missing))]
    failing = cases["index"].dropna().unique()
    if len(failing):
        rows = prices[prices.index.isin(failing)]
        header = f"{label}: {len(failing)} of {len(prices)} rows fail"
        return [header, *(f"  {e}" for e in _examples(rows))]
    return [f"{label}: {', '.join(cases['failure_case'].astype(str).drop_duplicates())}"]


def validate_prices(
    prices: pd.DataFrame, symbols: Collection[str], listings: Mapping[str, Listing]
) -> pd.DataFrame:
    """Return the prices unchanged if they follow every rule, otherwise report all problems."""
    try:
        return build_schema(symbols, listings).validate(prices, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        checks = cases["check"].astype(str)
        labels = checks.where(
            cases["schema_context"] != "Column", cases["column"].astype(str) + ": " + checks
        )
        lines = ["prices failed validation:"]
        for label, group in cases.groupby(labels, sort=False):
            lines += _block(str(label), group, prices, symbols, listings)
        raise InvalidPricesError("\n".join(lines)) from error
