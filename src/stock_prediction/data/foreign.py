"""What foreign investors bought and sold, as DNSE showed it that evening.

DNSE has this only since 2026-04-08, and a later download may say something else, so each
session is stored with the time we fetched it. One file per session, one row per symbol that
foreigners traded.

The totals include deals negotiated outside the order book (board T3), so they can be many times
the volume in the daily prices, and the values are as traded, not adjusted for dividends.
"""

import logging
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pandera.pandas as pa
from pyarrow.fs import (  # type: ignore[import-untyped]
    FileSelector,
    FileSystem,
    FileType,
    LocalFileSystem,
)

from stock_prediction.data.sources import DATA_READY, VN_TZ, _epoch, _get_json
from stock_prediction.online import open_source

logger = logging.getLogger(__name__)

# The endpoint allows 10,000 requests an hour; four at a time stays well under that.
MAX_PARALLEL_REQUESTS = 4
# VN30 has 30 names; a session with fewer rows than this is not the market we meant to store.
MIN_SYMBOLS = 25
_URL = "https://openapi.dnse.com.vn/price/{symbol}/foreign-trading"
_SESSION_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.parquet$")
COLUMNS = [
    "symbol",
    "session",
    "buy_volume",
    "buy_value",
    "sell_volume",
    "sell_value",
    "room",
    "last_time",
    "fetched_at",
]
_NUMBERS = ["buy_volume", "buy_value", "sell_volume", "sell_value", "room"]


class InvalidForeignError(Exception):
    """A session's foreign-trading table broke a rule, or the session is not final yet."""


def fetch(
    client: httpx.Client, auth: httpx.Auth, symbol: str, session: date
) -> dict[str, Any] | None:
    """The day's totals for one symbol, or None if foreigners did not trade it."""
    payload = _get_json(
        client,
        _URL.format(symbol=symbol),
        {"from": _epoch(session), "to": _epoch(session + timedelta(days=1)), "limit": 1},
        auth,
    )
    rows = payload.get("foreigners") or []
    if not rows:
        return None
    # Rows come newest first; the first of the day holds the totals across every board.
    row: dict[str, Any] = rows[0]
    return row


def session_table(
    client: httpx.Client,
    auth: httpx.Auth,
    symbols: Sequence[str],
    session: date,
    now: datetime,
) -> pd.DataFrame:
    """One row per symbol that foreigners traded, sorted by symbol."""
    fetched_at = pd.Timestamp(now.astimezone(UTC))

    def one(symbol: str) -> dict[str, Any] | None:
        row = fetch(client, auth, symbol, session)
        if row is None:
            return None
        return {
            "symbol": symbol,
            "session": pd.Timestamp(session),
            "buy_volume": int(row["totalBuyVolume"]),
            "buy_value": int(row["totalBuyTradedAmount"]),
            "sell_volume": int(row["totalSellVolume"]),
            "sell_value": int(row["totalSellTradedAmount"]),
            "room": int(row["foreignerOrderLimitQuantity"]),
            "last_time": pd.Timestamp(str(row["time"])),
            "fetched_at": fetched_at,
        }

    with ThreadPoolExecutor(MAX_PARALLEL_REQUESTS) as pool:
        rows = [row for row in pool.map(one, symbols) if row is not None]
    table = pd.DataFrame(rows, columns=COLUMNS)
    table["session"] = pd.to_datetime(table["session"]).astype("datetime64[us]")
    table["last_time"] = pd.to_datetime(table["last_time"]).astype("datetime64[us]")
    fetched = pd.to_datetime(table["fetched_at"], utc=True)
    table["fetched_at"] = fetched.astype("datetime64[us, UTC]")
    for name in _NUMBERS:
        table[name] = table[name].astype("int64")
    return table.sort_values("symbol", ignore_index=True)


def _on_session_day(table: pd.DataFrame) -> pd.Series:
    matched: pd.Series = table["last_time"].dt.normalize() == table["session"].dt.normalize()
    return matched


_SCHEMA = pa.DataFrameSchema(
    {
        "symbol": pa.Column(str),
        "session": pa.Column("datetime64[us]"),
        **{name: pa.Column("int64", pa.Check.ge(0)) for name in _NUMBERS[:-1]},
        # Negative when foreigners hold more than the limit allows, as GVR showed from November 2026
        "room": pa.Column("int64"),
        "last_time": pa.Column("datetime64[us]"),
        "fetched_at": pa.Column("datetime64[us, UTC]"),
    },
    checks=[
        pa.Check(_on_session_day, name="last_time_on_session"),
        pa.Check(lambda df: len(df) >= MIN_SYMBOLS, name="enough_symbols"),
    ],
    strict=True,
    coerce=False,
    unique=["symbol"],
)


def check(table: pd.DataFrame, session: date, now: datetime) -> pd.DataFrame:
    """Return the table unchanged if it may be written, otherwise raise."""
    local = now.astimezone(VN_TZ)
    if session == local.date() and local.time() < DATA_READY:
        raise InvalidForeignError(f"{session} is not ready before {DATA_READY.strftime('%H:%M')}")
    try:
        checked: pd.DataFrame = _SCHEMA.validate(table, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        broken = sorted({f"{c} {k}" for c, k in zip(cases["column"], cases["check"], strict=True)})
        raise InvalidForeignError(f"{session}: {', '.join(broken)}") from error
    return checked


def save(
    destination: str,
    symbols: Sequence[str],
    sessions: Sequence[date],
    client: httpx.Client,
    auth: httpx.Auth,
    now: datetime,
) -> None:
    """Fetch each session that is not stored yet and write it as soon as it is complete.

    The newest given session is fetched again even if a file already exists: the same evening
    may be run twice, and the later download is the one we want to keep. Only the newest one can
    fail the run. An older one that breaks a rule is tried again every evening with a warning,
    because it must not keep the sessions after it from being stored.
    """
    if not sessions:
        return
    filesystem, root = open_source(destination)
    if isinstance(filesystem, LocalFileSystem):
        Path(root).mkdir(parents=True, exist_ok=True)
    saved = set(_saved_sessions(filesystem, root))
    ordered = sorted(sessions)
    newest = ordered[-1]
    for session in ordered:
        path = _path(root, session)
        if session in saved and session != newest:
            continue
        table = session_table(client, auth, symbols, session, now)
        if session == newest:
            missing = sorted(set(symbols) - set(table["symbol"]))
            if missing:
                logger.warning("%s: no foreign trading for %s", session, ", ".join(missing))
        try:
            check(table, session, now)
        except InvalidForeignError as error:
            if session == newest:
                raise
            logger.warning("not stored: %s", error)
            continue
        table.to_parquet(path, filesystem=filesystem, index=False)
        _log_session(session, table)


def _saved_sessions(filesystem: FileSystem, root: str) -> list[date]:
    infos = filesystem.get_file_info(FileSelector(root, allow_not_found=True))
    found: list[date] = []
    for info in infos:
        if info.type != FileType.File:
            continue
        match = _SESSION_FILE.fullmatch(info.base_name)
        if match is None:
            continue
        try:
            found.append(date.fromisoformat(match.group(1)))
        except ValueError:
            continue
    return sorted(found)


def _path(root: str, session: date) -> str:
    return f"{root}/{session.isoformat()}.parquet"


def _log_session(session: date, table: pd.DataFrame) -> None:
    net = table["buy_value"] - table["sell_value"]
    bought = int(net.to_numpy().argmax())
    sold = int(net.to_numpy().argmin())
    logger.info(
        "%s: %d rows, largest buyer %s %+.1f bn VND, largest seller %s %+.1f bn VND",
        session,
        len(table),
        table["symbol"].iloc[bought],
        float(net.iloc[bought]) / 1e9,
        table["symbol"].iloc[sold],
        float(net.iloc[sold]) / 1e9,
    )
