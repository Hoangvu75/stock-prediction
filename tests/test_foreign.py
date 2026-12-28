from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pandas as pd
import pytest

from stock_prediction.data import sources
from stock_prediction.data.dnse_auth import DnseAuth
from stock_prediction.data.foreign import (
    COLUMNS,
    InvalidForeignError,
    check,
    fetch,
    save,
    session_table,
)
from stock_prediction.data.sources import VN_TZ, _epoch

SESSION = date(2026, 12, 28)
NOW = datetime(2026, 12, 28, 19, 0, tzinfo=VN_TZ)
AUTH = DnseAuth("test-key", "test-secret")
SYMBOLS = [f"S{i:02d}" for i in range(25)]
EXAMPLE = {
    "marketId": "STO",
    "boardId": "G4",
    "symbol": "BSR",
    "tradingSessionId": "99",
    "sellVolume": 11,
    "sellTradedAmount": 205700,
    "buyVolume": 0,
    "buyTradedAmount": 0,
    "totalSellVolume": 727411,
    "totalSellTradedAmount": 13439000700,
    "totalBuyVolume": 1197000,
    "totalBuyTradedAmount": 21596525000,
    "foreignerOrderLimitQuantity": 2401686003,
    "foreignerBuyPossibleQuantity": 2453576846,
    "time": "2026-12-28 15:33:02.676",
}


def client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def row(symbol: str, session: date = SESSION, **overrides: Any) -> dict[str, Any]:
    payload = {**EXAMPLE, "symbol": symbol, "time": f"{session.isoformat()} 15:33:02.676"}
    payload.update(overrides)
    return payload


def answering(
    rows: Mapping[tuple[str, date], dict[str, Any] | None] | None = None,
    seen: list[httpx.Request] | None = None,
    fail_on: date | None = None,
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        symbol = request.url.path.split("/")[2]
        start = datetime.fromtimestamp(int(request.url.params["from"]), VN_TZ).date()
        if fail_on is not None and start == fail_on:
            return httpx.Response(400, text="stop")
        if rows is None:
            body: dict[str, Any] | None = row(symbol, start)
        else:
            body = rows.get((symbol, start), row(symbol, start))
        if body is None:
            return httpx.Response(200, json={"foreigners": []})
        return httpx.Response(200, json={"foreigners": [body]})

    return client(handler)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources._get_json.retry, "sleep", lambda _: None)


def test_fetch_asks_for_one_vietnam_day_and_the_newest_row() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"foreigners": [EXAMPLE]})

    fetch(client(handler), AUTH, "BSR", SESSION)

    request = seen[0]
    parsed = urlparse(str(request.url))
    query = parse_qs(parsed.query)
    assert parsed.path == "/price/BSR/foreign-trading"
    assert query["limit"] == ["1"]
    assert int(query["from"][0]) == _epoch(SESSION)
    assert int(query["to"][0]) == _epoch(SESSION + timedelta(days=1))
    assert int(query["to"][0]) - int(query["from"][0]) == 24 * 60 * 60
    assert "X-Signature" in request.headers


def test_mapping_of_every_column() -> None:
    table = session_table(answering({("BSR", SESSION): EXAMPLE}), AUTH, ["BSR"], SESSION, NOW)

    assert list(table.columns) == COLUMNS
    record = table.iloc[0]
    assert record["symbol"] == "BSR"
    assert record["session"] == pd.Timestamp(SESSION)
    assert record["buy_volume"] == 1_197_000
    assert record["buy_value"] == 21_596_525_000
    assert record["sell_volume"] == 727_411
    assert record["sell_value"] == 13_439_000_700
    assert record["room"] == 2_401_686_003
    assert record["last_time"] == pd.Timestamp("2026-12-28 15:33:02.676")
    assert record["fetched_at"] == pd.Timestamp(NOW.astimezone(UTC))
    assert table["buy_volume"].dtype == "int64"
    assert table["buy_value"].dtype == "int64"
    assert table["sell_volume"].dtype == "int64"
    assert table["sell_value"].dtype == "int64"
    assert table["room"].dtype == "int64"
    assert str(table["last_time"].dtype) == "datetime64[us]"
    assert str(table["session"].dtype) == "datetime64[us]"
    assert str(table["fetched_at"].dtype) == "datetime64[us, UTC]"


def test_session_table_is_sorted_by_symbol_and_shares_one_fetched_at() -> None:
    table = session_table(answering(), AUTH, ["S01", "S00"], SESSION, NOW)

    assert list(table["symbol"]) == ["S00", "S01"]
    assert table["fetched_at"].iloc[0] == table["fetched_at"].iloc[1]


@pytest.mark.parametrize("payload", [{}, {"foreigners": []}, {"foreigners": None}])
def test_no_trading_gives_no_row(payload: dict[str, Any]) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    assert fetch(client(handler), AUTH, "BSR", SESSION) is None
    table = session_table(client(handler), AUTH, ["BSR"], SESSION, NOW)
    assert table.empty
    assert list(table.columns) == COLUMNS


def _good_table(session: date = SESSION) -> pd.DataFrame:
    return session_table(answering(), AUTH, SYMBOLS, session, NOW)


def test_save_writes_one_file_per_session_and_skips_stored_ones_except_the_newest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    first, second = date(2026, 12, 25), SESSION
    seen: list[httpx.Request] = []
    save(str(tmp_path), SYMBOLS, [first, second], answering(seen=seen), AUTH, NOW)
    assert (tmp_path / "2026-12-25.parquet").is_file()
    assert (tmp_path / "2026-12-28.parquet").is_file()
    stored = pd.read_parquet(tmp_path / "2026-12-25.parquet")
    before = stored.copy()
    seen.clear()

    later = datetime(2026, 12, 28, 21, 0, tzinfo=VN_TZ)
    changed = {
        (symbol, second): row(symbol, second, totalBuyVolume=2_000_000) for symbol in SYMBOLS
    }
    save(str(tmp_path), SYMBOLS, [first, second], answering(changed, seen), AUTH, later)

    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "2026-12-25.parquet"), before)
    newest = pd.read_parquet(tmp_path / "2026-12-28.parquet")
    assert set(newest["buy_volume"]) == {2_000_000}
    assert newest["fetched_at"].iloc[0] == pd.Timestamp(later.astimezone(UTC))
    requested = {datetime.fromtimestamp(int(r.url.params["from"]), VN_TZ).date() for r in seen}
    assert requested == {second}
    assert "2026-12-28: 25 rows" in caplog.text
    assert "largest buyer" in caplog.text
    assert "largest seller" in caplog.text


def test_an_interrupted_run_goes_on_where_it_stopped(tmp_path: Path) -> None:
    first, second = date(2026, 12, 25), SESSION
    with pytest.raises(httpx.HTTPStatusError):
        save(str(tmp_path), SYMBOLS, [first, second], answering(fail_on=second), AUTH, NOW)

    assert (tmp_path / "2026-12-25.parquet").is_file()
    assert not (tmp_path / "2026-12-28.parquet").exists()
    kept = pd.read_parquet(tmp_path / "2026-12-25.parquet")

    save(str(tmp_path), SYMBOLS, [first, second], answering(), AUTH, NOW)

    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "2026-12-25.parquet"), kept)
    assert (tmp_path / "2026-12-28.parquet").is_file()


def _earlier_kept(
    tmp_path: Path,
    symbols: list[str],
    rows: Mapping[tuple[str, date], dict[str, Any] | None] | None,
) -> None:
    first, second = date(2026, 12, 25), SESSION
    save(str(tmp_path), SYMBOLS, [first], answering(), AUTH, NOW)
    held = (tmp_path / "2026-12-25.parquet").read_bytes()

    with pytest.raises(InvalidForeignError):
        save(str(tmp_path), symbols, [first, second], answering(rows), AUTH, NOW)

    assert (tmp_path / "2026-12-25.parquet").read_bytes() == held
    assert not (tmp_path / "2026-12-28.parquet").exists()


def test_a_negative_number_is_refused_and_keeps_earlier_files(tmp_path: Path) -> None:
    second = SESSION
    rows = {(symbol, second): row(symbol, second, totalBuyVolume=-1) for symbol in SYMBOLS}
    _earlier_kept(tmp_path, SYMBOLS, rows)


def test_a_duplicate_symbol_is_refused_and_keeps_earlier_files(tmp_path: Path) -> None:
    _earlier_kept(tmp_path, [*SYMBOLS, SYMBOLS[0]], None)


def test_last_time_off_the_session_is_refused_and_keeps_earlier_files(tmp_path: Path) -> None:
    second = SESSION
    rows = {
        (symbol, second): row(symbol, second, time="2026-12-27 15:33:02.676") for symbol in SYMBOLS
    }
    _earlier_kept(tmp_path, SYMBOLS, rows)


def test_fewer_than_25_symbols_is_refused_and_keeps_earlier_files(tmp_path: Path) -> None:
    _earlier_kept(tmp_path, SYMBOLS[:24], None)


def test_today_before_sixteen_is_refused(tmp_path: Path) -> None:
    early = datetime(2026, 12, 28, 15, 59, tzinfo=VN_TZ)
    with pytest.raises(InvalidForeignError, match="16:00"):
        save(str(tmp_path), SYMBOLS, [SESSION], answering(), AUTH, early)
    assert not list(tmp_path.glob("*.parquet"))

    check(_good_table(), SESSION, NOW)


def test_a_missing_symbol_on_the_newest_session_is_only_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    symbols = [*SYMBOLS, "ZZZ"]
    missing = {("ZZZ", SESSION): None}

    save(str(tmp_path), symbols, [SESSION], answering(missing), AUTH, NOW)

    table = pd.read_parquet(tmp_path / "2026-12-28.parquet")
    assert "ZZZ" not in set(table["symbol"])
    assert len(table) == 25
    assert "no foreign trading for ZZZ" in caplog.text


def test_a_bad_older_session_does_not_stop_the_newest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    older = date(2026, 12, 25)
    rows = {("S03", older): row("S03", older, totalSellVolume=-1)}

    save(str(tmp_path), SYMBOLS, [older, SESSION], answering(rows), AUTH, NOW)

    assert [path.name for path in tmp_path.glob("*.parquet")] == ["2026-12-28.parquet"]
    assert "not stored: 2026-12-25: sell_volume greater_than_or_equal_to(0)" in caplog.text


def test_room_may_be_negative(tmp_path: Path) -> None:
    rows = {("S03", SESSION): row("S03", foreignerOrderLimitQuantity=-21_358_796)}

    save(str(tmp_path), SYMBOLS, [SESSION], answering(rows), AUTH, NOW)

    table = pd.read_parquet(tmp_path / "2026-12-28.parquet").set_index("symbol")
    assert table.loc["S03", "room"] == -21_358_796


def test_check_accepts_a_clean_table() -> None:
    table = _good_table()
    pd.testing.assert_frame_equal(check(table, SESSION, NOW), table)
