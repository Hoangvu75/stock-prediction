from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stock_prediction.data.compare import compare_sources
from stock_prediction.data.ingest import fetch_all, write_atomically
from stock_prediction.data.sources import NoDataError

START, END = date(2026, 1, 1), date(2026, 1, 31)


def prices(closes: dict[str, float], volumes: dict[str, int] | None = None) -> pd.DataFrame:
    days = list(closes)
    close = list(closes.values())
    return pd.DataFrame(
        {
            "date": pd.to_datetime(days),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [(volumes or {}).get(day, 100) for day in days],
        }
    )


class FakeSource:
    name = "fake"

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        if symbol == "BAD":
            raise NoDataError(symbol)
        return prices({"2026-01-05": 10.0, "2026-01-06": 11.0})


def test_one_failing_symbol_fails_the_run() -> None:
    with pytest.raises(NoDataError):
        fetch_all(FakeSource(), ["AAA", "BAD"], START, END)


def test_same_data_gives_identical_files(tmp_path: Path) -> None:
    """Symbol order must not matter, or DVC would see a new version every run."""
    for name, symbols in {"a": ["AAA", "BBB"], "b": ["BBB", "AAA"]}.items():
        frame = fetch_all(FakeSource(), symbols, START, END)
        write_atomically(frame, tmp_path / f"{name}.parquet")

    assert (tmp_path / "a.parquet").read_bytes() == (tmp_path / "b.parquet").read_bytes()
    assert not list(tmp_path.glob("*.tmp"))


def test_compare_counts_each_kind_of_disagreement() -> None:
    primary = prices(
        {"2026-01-05": 100, "2026-01-06": 101, "2026-01-07": 102, "2026-01-09": 103}
    ).assign(symbol="AAA")
    # Half the price level (another adjustment base), 01-06 missing, 01-08 is a holiday row,
    # and 01-09 has a wrong price
    other = prices(
        {"2026-01-05": 50, "2026-01-07": 51, "2026-01-08": 51, "2026-01-09": 60},
        volumes={"2026-01-08": 0},
    ).assign(symbol="AAA")

    row = compare_sources(primary, other).loc["AAA"]

    assert row.to_dict() == {
        "sessions": 4,
        "missing_in_primary": 0,
        "missing_in_other": 1,
        "non_sessions_in_other": 1,
        "return_mismatches": 1,
    }
