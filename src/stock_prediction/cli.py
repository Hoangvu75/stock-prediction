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
from stock_prediction.data.validate import InvalidPricesError, repair_ohlc, validate_prices
from stock_prediction.evaluation import score, walk_forward
from stock_prediction.features import build_features
from stock_prediction.listings import load_listings
from stock_prediction.models import BASELINES
from stock_prediction.target import build_target
from stock_prediction.universe import Universe

logger = logging.getLogger(__name__)

SOURCES: dict[str, Callable[[httpx.Client], PriceSource]] = {
    "dnse": DnseSource,
    "yahoo": YahooSource,
}
# A source that needs more repairs than this is broken and should not be patched silently.
MAX_REPAIRED_SHARE = 0.005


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


def validate(args: argparse.Namespace) -> None:
    symbols = Universe.load(args.universe).all_symbols()
    listings = load_listings(args.listings)
    prices, repaired = repair_ohlc(pd.read_parquet(_prices_path(args.raw_dir, "dnse")))
    count = int(repaired.sum())
    level = logging.WARNING if count else logging.INFO
    logger.log(level, "widened high/low to include open/close on %d of %d rows", count, len(prices))
    try:
        if count > MAX_REPAIRED_SHARE * len(prices):
            raise InvalidPricesError(
                f"{count} of {len(prices)} rows needed repair, more than {MAX_REPAIRED_SHARE:.1%}"
            )
        validated = validate_prices(prices, symbols, listings)
    except InvalidPricesError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
    write_atomically(validated, args.output)


def features(args: argparse.Namespace) -> None:
    prices = pd.read_parquet(args.prices)
    outputs = {"features": build_features(prices), "target": build_target(prices)}
    for name, frame in outputs.items():
        write_atomically(frame, args.output_dir / f"{name}.parquet")
        logger.info(
            "%s: %d rows, %s to %s",
            name,
            len(frame),
            frame["date"].min().date(),
            frame["date"].max().date(),
        )


def evaluate(args: argparse.Namespace) -> None:
    # MLflow takes seconds to import, which the other commands should not pay for
    from stock_prediction.tracking import log_evaluation

    files = [args.features_dir / "features.parquet", args.features_dir / "target.parquet"]
    data = pd.read_parquet(files[0]).merge(
        pd.read_parquet(files[1]), on=["symbol", "date"], validate="one_to_one"
    )
    predictions = walk_forward(data, BASELINES)
    write_atomically(predictions, args.output_dir / "predictions.parquet")
    logger.info(
        "evaluated %d folds, test sessions %s to %s",
        predictions["fold"].nunique(),
        predictions["date"].min().date(),
        predictions["date"].max().date(),
    )
    by_model = score(predictions, ["model"]).set_index("model")
    per_fold = pd.DataFrame(
        {
            str(model): scores.set_index("fold")["rank_ic"]
            for model, scores in score(predictions, ["model", "fold"]).groupby("model", sort=False)
        }
    )
    for title, table in {"score by model": by_model, "rank_ic per fold": per_fold}.items():
        logger.info("%s:\n%s", title, table.to_string(float_format="{:.4f}".format))
    log_evaluation(predictions, BASELINES, files)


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

    command = commands.add_parser("validate", help="repair and validate DNSE prices")
    command.add_argument("--universe", type=Path, default=Path("config/universe.yaml"))
    command.add_argument("--listings", type=Path, default=Path("config/listings.yaml"))
    command.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    command.add_argument("--output", type=Path, default=Path("data/validated/prices.parquet"))
    command.set_defaults(run=validate)

    command = commands.add_parser("features", help="build features and the prediction target")
    command.add_argument("--prices", type=Path, default=Path("data/validated/prices.parquet"))
    command.add_argument("--output-dir", type=Path, default=Path("data/features"))
    command.set_defaults(run=features)

    command = commands.add_parser("evaluate", help="walk-forward evaluation of the baselines")
    command.add_argument("--features-dir", type=Path, default=Path("data/features"))
    command.add_argument("--output-dir", type=Path, default=Path("data/evaluation"))
    command.set_defaults(run=evaluate)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args()
    args.run(args)
