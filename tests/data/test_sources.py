from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import httpx
import pandas as pd
import pytest

from stock_prediction.data import sources
from stock_prediction.data.dnse_auth import DnseAuth
from stock_prediction.data.sources import (
    VN_TZ,
    DnseSource,
    NoDataError,
    PriceSource,
    YahooSource,
    dnse_sessions,
    latest_complete_day,
)

START, END = date(2022, 12, 1), date(2022, 12, 28)


def vn(day: int, hour: int) -> int:
    return int(datetime(2022, 12, day, hour, tzinfo=VN_TZ).timestamp())


def client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def replying(payload: Any) -> httpx.Client:
    return client(lambda _: httpx.Response(200, json=payload))


def dnse(client: httpx.Client) -> DnseSource:
    return DnseSource(client, DnseAuth("test-key", "test-secret"))


def dnse_payload(stamps: list[int], closes: list[float], volumes: list[int]) -> dict[str, Any]:
    return {"t": stamps, "o": closes, "h": closes, "l": closes, "c": closes, "v": volumes}


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources._get_json.retry, "sleep", lambda _: None)


def test_dnse_converts_to_vnd_and_vietnam_dates() -> None:
    # 07:00 in Vietnam is midnight UTC; both candle styles the API uses must map to the same day
    payload = dnse_payload([vn(26, 7), vn(27, 9)], [41.64, 42.0], [100, 200])

    frame = dnse(replying(payload)).fetch("FPT", START, END)

    assert frame["date"].tolist() == [pd.Timestamp(2022, 12, 26), pd.Timestamp(2022, 12, 27)]
    assert frame["close"].tolist() == [41640.0, 42000.0]


def test_partial_duplicate_candle_is_dropped() -> None:
    """The real API returns two candles for 2022-12-27; the smaller volume is the partial one."""
    payload = dnse_payload([vn(27, 7), vn(27, 9)], [41.64, 41.69], [123_900, 805_200])

    frame = dnse(replying(payload)).fetch("FPT", START, END)

    assert frame["volume"].tolist() == [805_200]


def test_candles_after_the_end_date_are_dropped() -> None:
    payload = dnse_payload([vn(28, 9), vn(29, 9)], [1.0, 2.0], [1, 1])

    assert len(dnse(replying(payload)).fetch("FPT", START, END)) == 1


def test_yahoo_drops_nulls_and_applies_adjustment_to_all_prices() -> None:
    quote = {
        "open": [100, None],
        "high": [120, None],
        "low": [80, None],
        "close": [100, None],
        "volume": [10, None],
    }
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [vn(26, 9), vn(27, 9)],
                    "indicators": {"quote": [quote], "adjclose": [{"adjclose": [50, None]}]},
                }
            ]
        }
    }

    frame = YahooSource(replying(payload)).fetch("FPT", START, END)

    assert frame[["open", "high", "low", "close"]].to_numpy().tolist() == [[50, 60, 40, 50]]


@pytest.mark.parametrize(
    ("source", "payload"),
    [(dnse, {"t": []}), (YahooSource, {"chart": {"result": None}})],
)
def test_empty_answer_is_an_error(
    source: Callable[[httpx.Client], PriceSource], payload: Any
) -> None:
    with pytest.raises(NoDataError, match="XXX"):
        source(replying(payload)).fetch("XXX", START, END)


@pytest.mark.parametrize(("status", "expected_calls"), [(503, 4), (429, 4), (400, 1)])
def test_only_transient_errors_are_retried(status: int, expected_calls: int) -> None:
    signatures = []

    def handler(request: httpx.Request) -> httpx.Response:
        signatures.append(request.headers["X-Signature"])
        return httpx.Response(status, text="reason given by DNSE")

    with pytest.raises(httpx.HTTPStatusError) as error:
        dnse(client(handler)).fetch("FPT", START, END)
    assert len(signatures) == expected_calls
    assert len(set(signatures)) == expected_calls  # DNSE rejects a signature it has seen
    assert error.value.__notes__ == ["reason given by DNSE"]


def test_dnse_sessions_are_signed_and_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://openapi.dnse.com.vn/market/working-dates"
        assert "X-Signature" in request.headers
        return httpx.Response(200, json={"workingDates": ["2026-12-25", "2026-12-28"]})

    sessions = dnse_sessions(client(handler), DnseAuth("test-key", "test-secret"))

    assert sessions == [date(2026, 12, 25), date(2026, 12, 28)]


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-12-23T15:59:00+07:00", date(2026, 12, 22)),
        ("2026-12-23T16:00:00+07:00", date(2026, 12, 23)),
        ("2026-12-22T18:00:00+00:00", date(2026, 12, 22)),  # already the 23rd in Vietnam
    ],
)
def test_todays_candle_is_used_only_after_the_close(now: str, expected: date) -> None:
    assert latest_complete_day(datetime.fromisoformat(now)) == expected
