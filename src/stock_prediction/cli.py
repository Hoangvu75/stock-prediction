"""Command line entry point. Each subcommand is one pipeline step."""

import argparse
import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd

from stock_prediction.data.compare import compare_sources
from stock_prediction.data.ingest import fetch_all, write_atomically
from stock_prediction.data.sources import (
    DnseSource,
    PriceSource,
    YahooSource,
    latest_complete_day,
)
from stock_prediction.universe import Universe

SOURCES: dict[str, Callable[[httpx.Client], PriceSource]] = {
    "dnse": DnseSource,
    "yahoo": YahooSource,
}


def _prices_path(raw_dir: Path, source: str) -> Path:
    return raw_dir / f"prices_{source}.parquet"


def ingest(args: argparse.Namespace) -> None:
    symbols = Universe.load(args.universe).all_symbols()
    end = args.end or latest_complete_day(datetime.now(UTC))
    # Yahoo rejects the default httpx user agent
    with httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0"}) as client:
        prices = fetch_all(SOURCES[args.source](client), symbols, args.start, end)
    write_atomically(prices, _prices_path(args.raw_dir, args.source))


def compare(args: argparse.Namespace) -> None:
    primary, other = (
        pd.read_parquet(_prices_path(args.raw_dir, source)) for source in ("dnse", "yahoo")
    )
    print(compare_sources(primary, other).to_string())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stock-prediction")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("ingest", help="download daily prices")
    command.add_argument("--source", choices=SOURCES, default="dnse")
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--start", type=date.fromisoformat, default=date(2016, 1, 1))
    command.add_argument("--end", type=date.fromisoformat, help="default: last completed day")
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.set_defaults(run=ingest)

    command = commands.add_parser("compare", help="cross-check DNSE against Yahoo")
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.set_defaults(run=compare)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args()
    args.run(args)
