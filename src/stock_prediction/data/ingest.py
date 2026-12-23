"""Download the full price history for a list of symbols."""

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from stock_prediction.data.sources import PriceSource

logger = logging.getLogger(__name__)

MAX_PARALLEL_REQUESTS = 4  # be polite to free sources


def fetch_all(source: PriceSource, symbols: Sequence[str], start: date, end: date) -> pd.DataFrame:
    """Fetch every symbol; any failure fails the whole run, so gaps are never silent.

    The whole history is fetched each time because adjusted prices change retroactively
    whenever a company pays a dividend or issues shares.
    """

    def fetch(symbol: str) -> pd.DataFrame:
        frame = source.fetch(symbol, start, end)
        frame.insert(0, "symbol", symbol)
        return frame

    with ThreadPoolExecutor(MAX_PARALLEL_REQUESTS) as pool:
        frames = list(pool.map(fetch, symbols))
    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["symbol", "date"], ignore_index=True)
    logger.info(
        "%s: %d rows, %d symbols, %s to %s",
        source.name,
        len(prices),
        prices["symbol"].nunique(),
        prices["date"].min().date(),
        prices["date"].max().date(),
    )
    return prices


def write_atomically(frame: pd.DataFrame, path: Path) -> None:
    """Write next to the target, then swap, so a crash never leaves a half-written file.

    The file holds no timestamp of its own: identical data must give identical bytes, otherwise
    DVC would record a new version on every run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
