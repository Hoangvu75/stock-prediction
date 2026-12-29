"""Run our features through Feast and compare the result with our own files."""

import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from feast import FeatureService, FeatureStore
from feast.errors import FeatureServiceNotFoundException, FeatureViewNotFoundException
from feast.online_response import OnlineResponse
from feast.protos.feast.serving.ServingService_pb2 import FieldStatus

HERE = Path(__file__).resolve().parent
VIETNAM = ZoneInfo("Asia/Ho_Chi_Minh")
# After the close, when the price of the session is known
KNOWN = time(15)
# When we ask: the evening of the session
EVENING = time(19)

COMPANY = "DEMO"
# A made-up company: last day of the quarter, moment of publication, growth of the profit
REPORTS = [
    (datetime(2026, 6, 30, tzinfo=VIETNAM), datetime(2026, 7, 30, 17, tzinfo=VIETNAM), 0.05),
    (datetime(2026, 9, 30, tzinfo=VIETNAM), datetime(2026, 10, 28, 17, tzinfo=VIETNAM), -0.30),
]
REPORT_EVENINGS = ["2026-10-01", "2026-10-27", "2026-10-28", "2026-10-29"]


class LabError(Exception):
    """Something has to be done first; the message says what."""


@dataclass
class Training:
    """How the training table from Feast compares with our own file."""

    asked: int
    both: int
    largest: float
    only_feast: int
    only_ours: int
    seconds: float


@dataclass
class Online:
    """How the online store compares with the newest session of our own file."""

    session: str
    symbols: int
    found: int
    identical: int


def our_file(folder: Path, name: str) -> Any:
    path = folder.parent / "data" / "features" / name
    if not path.is_file():
        raise LabError(f"{name} is missing: run `uv run dvc checkout` in the repository")
    # Written by pandas 3, whose text columns Feast does not know
    return pd.read_parquet(path).astype({"symbol": "object"})


def at(sessions: Any, clock: time) -> Any:
    """The moment of each session at that time in Vietnam, in UTC."""
    moment = sessions + timedelta(hours=clock.hour, minutes=clock.minute)
    return moment.dt.tz_localize(VIETNAM).dt.tz_convert("UTC")


def open_store(folder: Path) -> FeatureStore:
    if not (folder / "local" / "prices.parquet").is_file():
        raise LabError("local/prices.parquet is missing: run `lab.py prepare` first")
    if not (folder / "local" / "registry.db").is_file():
        raise LabError("Feast knows no features yet: run `feast apply` first")
    # With DuckDB, Feast looks for local/*.parquet in the current folder, not in the project
    os.chdir(folder)
    return FeatureStore(str(folder))


def names_in(service: FeatureService) -> list[str]:
    return [field.name for view in service.feature_view_projections for field in view.features]


def table(rows: list[tuple[str, ...]]) -> str:
    """The first column to the left, the others to the right."""
    widths = [max(len(cell) for cell in column) for column in zip(*rows, strict=True)]
    lines = []
    for first, *others in rows:
        cells = [first.ljust(widths[0])]
        cells += [cell.rjust(width) for cell, width in zip(others, widths[1:], strict=True)]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def prepare(folder: Path) -> None:
    features = our_file(folder, "features.parquet")
    local = folder / "local"
    local.mkdir(exist_ok=True)

    prices = features.drop(columns="date")
    prices.insert(1, "known_at", at(features["date"], KNOWN))
    prices.to_parquet(local / "prices.parquet", index=False)

    reports = pd.DataFrame(REPORTS, columns=["quarter_end", "published_at", "profit_growth"])
    reports.insert(0, "symbol", COMPANY)
    for column in ("quarter_end", "published_at"):
        reports[column] = reports[column].dt.tz_convert("UTC").dt.as_unit("us")
    reports.to_parquet(local / "reports.parquet", index=False)

    newest = f"{features['date'].max():%Y-%m-%d}"
    print(
        table(
            [
                ("file", "rows", "newest"),
                ("local/prices.parquet", f"{len(prices):,}", newest),
                ("local/reports.parquet", f"{len(reports):,}", f"{REPORTS[-1][1]:%Y-%m-%d}"),
            ]
        )
    )


def compare_training(store: FeatureStore, folder: Path) -> Training:
    service = store.get_feature_service("model_v8")
    names = names_in(service)
    ours = our_file(folder, "features.parquet")
    asked = our_file(folder, "target.parquet")[["symbol", "date"]]
    asked["event_timestamp"] = at(asked["date"], EVENING)

    start = perf_counter()
    question = asked[["symbol", "event_timestamp"]]
    answer = store.get_historical_features(entity_df=question, features=service).to_df()
    seconds = perf_counter() - start

    # Feast returns the rows in another order
    rows = question.merge(
        answer, on=["symbol", "event_timestamp"], how="left", validate="one_to_one"
    )
    from_feast = rows[names].to_numpy(dtype="float64")
    rows = asked.merge(ours, on=["symbol", "date"], how="left", validate="one_to_one")
    from_ours = rows[names].to_numpy(dtype="float64")

    in_feast = ~np.isnan(from_feast).any(axis=1)
    in_ours = ~np.isnan(from_ours).any(axis=1)
    both = in_feast & in_ours
    return Training(
        asked=len(asked),
        both=int(both.sum()),
        largest=float(np.abs(from_feast[both] - from_ours[both]).max(initial=0)),
        only_feast=int((in_feast & ~in_ours).sum()),
        only_ours=int((in_ours & ~in_feast).sum()),
        seconds=seconds,
    )


def compare_online(store: FeatureStore, folder: Path) -> Online:
    service = store.get_feature_service("model_v8")
    names = names_in(service)
    ours = our_file(folder, "features.parquet")
    session = ours["date"].max()
    newest = ours[ours["date"] == session]
    symbols = newest["symbol"].tolist()
    answer = store.get_online_features(
        features=service, entity_rows=[{"symbol": symbol} for symbol in symbols]
    ).to_dict()
    online = pd.DataFrame(answer)[names].to_numpy(dtype="float64")
    return Online(
        session=f"{session:%Y-%m-%d}",
        symbols=len(symbols),
        found=int((~np.isnan(online)).any(axis=1).sum()),
        identical=int((online == newest[names].to_numpy()).all(axis=1).sum()),
    )


def compare(folder: Path) -> None:
    store = open_store(folder)
    training = compare_training(store, folder)
    print("Training table: Feast and our own file")
    print(
        table(
            [
                ("rows asked", f"{training.asked:,}"),
                ("rows where both have features", f"{training.both:,}"),
                ("largest difference", f"{training.largest:g}"),
                ("rows where only Feast has a value", f"{training.only_feast:,}"),
                ("rows where only we have a value", f"{training.only_ours:,}"),
                ("seconds", f"{training.seconds:.1f}"),
            ]
        )
    )

    online = compare_online(store, folder)
    print(f"\nOnline store: the session of {online.session}")
    if online.found == 0:
        print("It is empty: run `feast materialize` first")
        return
    print(
        table(
            [
                ("symbols", f"{online.symbols}"),
                ("identical to our own file", f"{online.identical}"),
            ]
        )
    )


def newest_value(response: OnlineResponse) -> tuple[datetime, str]:
    """When the last feature became known, and what Feast says about its age."""
    # Feast returns a value that is older than the ttl too: only the status tells
    result = response.proto.results[-1]
    moment = datetime.fromtimestamp(result.event_timestamps[0].seconds, VIETNAM)
    return moment, FieldStatus.Name(result.statuses[0])


def online(folder: Path, symbol: str, service_name: str) -> None:
    store = open_store(folder)
    service = store.get_feature_service(service_name)
    start = perf_counter()
    response = store.get_online_features(features=service, entity_rows=[{"symbol": symbol}])
    answer = response.to_dict()
    milliseconds = 1000 * (perf_counter() - start)

    values = {name: answer[name][0] for name in names_in(service)}
    if all(value is None for value in values.values()):
        raise LabError(
            f"The online store has nothing for {symbol}: "
            "check the symbol, or run `feast materialize` first"
        )
    print(f"{symbol}, the {len(values)} features of {service_name}")
    print(
        table(
            [(name, "empty" if value is None else f"{value:.6f}") for name, value in values.items()]
        )
    )
    known_at, status = newest_value(response)
    print(f"\nknown at {known_at:%Y-%m-%d %H:%M}, status {status}, {milliseconds:.1f} milliseconds")


def report_values(store: FeatureStore) -> list[tuple[str, float, float]]:
    """Each evening with the value from `reports` and the value from `reports_wrong`."""
    evenings = pd.DataFrame({"symbol": COMPANY, "date": pd.to_datetime(REPORT_EVENINGS)})
    evenings["event_timestamp"] = at(evenings["date"], EVENING)
    answer = store.get_historical_features(
        entity_df=evenings,
        features=["reports:profit_growth", "reports_wrong:profit_growth"],
        full_feature_names=True,
    ).to_df()
    return [
        (
            f"{row.date:%Y-%m-%d}",
            float(row.reports__profit_growth),
            float(row.reports_wrong__profit_growth),
        )
        for row in answer.sort_values("date").itertuples()
    ]


def reports(folder: Path) -> None:
    rows = report_values(open_store(folder))
    print(f"Growth of the profit of {COMPANY}, as known at {EVENING:%H:%M}")
    print(
        table(
            [
                ("evening", "reports", "reports_wrong"),
                *((evening, f"{right:+.2f}", f"{wrong:+.2f}") for evening, right, wrong in rows),
            ]
        )
    )


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lab.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="write the files that Feast reads")
    commands.add_parser("compare", help="compare Feast with our own files")
    one = commands.add_parser("online", help="show what the API would get for one symbol")
    one.add_argument("symbol", metavar="SYMBOL")
    one.add_argument("--service", default="model_v8", help="default: %(default)s")
    commands.add_parser("reports", help="show why the timestamp field matters")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, folder: Path = HERE) -> None:
    args = parse(argv)
    # Here, not at the top: importing Feast turns some warnings on again
    warnings.simplefilter("ignore")
    try:
        if args.command == "prepare":
            prepare(folder)
        elif args.command == "compare":
            compare(folder)
        elif args.command == "online":
            online(folder, args.symbol, args.service)
        else:
            reports(folder)
    except LabError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    except (FeatureServiceNotFoundException, FeatureViewNotFoundException) as error:
        print(f"{error}: check the name, or run `feast apply` first", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
