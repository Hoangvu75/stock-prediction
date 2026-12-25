"""Daily price sources.

Every source returns the same shape, one row per session in ascending order:
date (midnight, no timezone), open, high, low, close (VND, adjusted) and volume (shares).
"""

from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
OHLC = ["open", "high", "low", "close"]
COLUMNS = ["date", *OHLC, "volume"]

# HOSE closes at 15:00; leave time for sources to publish the final candle.
DATA_READY = time(16, 0)


class NoDataError(Exception):
    """The source answered but has no prices for this symbol."""


class PriceSource(Protocol):
    @property
    def name(self) -> str: ...

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...


def latest_complete_day(now: datetime) -> date:
    """Last day whose candle is final. During a session, today's candle is still changing."""
    local = now.astimezone(VN_TZ)
    return local.date() if local.time() >= DATA_READY else local.date() - timedelta(days=1)


def _is_transient(error: BaseException) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)


@retry(
    retry=retry_if_exception(_is_transient),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=20),
    reraise=True,
)
def _get_json(
    client: httpx.Client, url: str, params: dict[str, str | int], auth: httpx.Auth | None = None
) -> Any:
    response = client.get(url, params=params, auth=auth)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        error.add_note(response.text[:500])  # the source's own explanation
        raise
    return response.json()


def _epoch(day: date) -> int:
    return int(datetime.combine(day, time(), VN_TZ).astimezone(UTC).timestamp())


def _normalise(frame: pd.DataFrame, epoch_seconds: Any, end: date) -> pd.DataFrame:
    stamps = pd.to_datetime(pd.Series(epoch_seconds, dtype="int64"), unit="s", utc=True)
    frame["date"] = stamps.dt.tz_convert(VN_TZ).dt.tz_localize(None).dt.normalize()
    frame = frame.dropna(subset=OHLC)
    frame = frame[frame["date"] <= pd.Timestamp(end)]
    frame[OHLC] = frame[OHLC].astype("float64").round(2)
    frame["volume"] = frame["volume"].fillna(0).astype("int64")
    # Two candles on one day means one of them is partial, and it has the smaller volume.
    frame = frame.sort_values(["date", "volume"]).drop_duplicates("date", keep="last")
    return frame[COLUMNS].reset_index(drop=True)


def dnse_sessions(client: httpx.Client, auth: httpx.Auth) -> list[date]:
    """Sessions from today, or from the next one if today is none, up to a year ahead."""
    payload = _get_json(client, "https://openapi.dnse.com.vn/market/working-dates", {}, auth)
    return [date.fromisoformat(day) for day in payload["workingDates"]]


class DnseSource:
    """DNSE's official OpenAPI. It needs an API key, which comes with a DNSE account."""

    name = "dnse"
    _url = "https://openapi.dnse.com.vn/price/ohlc"

    def __init__(self, client: httpx.Client, auth: httpx.Auth) -> None:
        self._client = client
        self._auth = auth

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        payload = _get_json(
            self._client,
            self._url,
            {
                "type": "STOCK",
                "symbol": symbol,
                "resolution": "1D",
                "from": _epoch(start),
                "to": _epoch(end + timedelta(days=1)),
            },
            self._auth,
        )
        if not payload.get("t"):
            raise NoDataError(f"{self.name}: no prices for {symbol}")
        frame = pd.DataFrame({name: payload[name[0]] for name in [*OHLC, "volume"]})
        frame[OHLC] *= 1000  # quoted in thousands of VND
        return _normalise(frame, payload["t"], end)


class YahooSource:
    """Yahoo Finance, for cross-checking only: personal use, and it only covers HOSE listings."""

    name = "yahoo"
    _url = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        payload = _get_json(
            self._client,
            f"{self._url}{symbol}.VN",
            {
                "interval": "1d",
                "period1": _epoch(start),
                "period2": _epoch(end + timedelta(days=1)),
            },
        )
        result = (payload["chart"]["result"] or [{}])[0]
        if not result.get("timestamp"):
            raise NoDataError(f"{self.name}: no prices for {symbol}")
        indicators = result["indicators"]
        frame = pd.DataFrame({name: indicators["quote"][0][name] for name in [*OHLC, "volume"]})
        adjusted = pd.Series(indicators["adjclose"][0]["adjclose"], dtype="float64")
        frame[OHLC] = frame[OHLC].astype("float64").mul(adjusted / frame["close"], axis=0)
        return _normalise(frame, result["timestamp"], end)
