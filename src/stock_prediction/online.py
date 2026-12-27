"""Copy finished sessions from the offline store into PostgreSQL."""

import logging
import math
import os
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import pyarrow  # type: ignore[import-untyped]
from psycopg import Connection
from psycopg.types.json import Jsonb
from pyarrow.fs import (  # type: ignore[import-untyped]
    FileSelector,
    FileSystem,
    FileType,
    LocalFileSystem,
    S3FileSystem,
)

logger = logging.getLogger(__name__)

# Held until commit, so two runs cannot delete and insert the same session at once
LOCK = 0x53504D54
_INDEX = {"symbol", "date"}

_TABLES = """
CREATE TABLE IF NOT EXISTS features (
    symbol text,
    session date,
    features jsonb NOT NULL,
    PRIMARY KEY (symbol, session)
);
-- The API asks for the latest session on every request; the primary key starts with the symbol
CREATE INDEX IF NOT EXISTS features_session ON features (session);
CREATE TABLE IF NOT EXISTS predictions (
    symbol text,
    session date,
    prediction double precision NOT NULL,
    model_version integer NOT NULL,
    PRIMARY KEY (symbol, session)
);
-- Deferred: an older image inserts features before predictions
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'features_have_predictions'
          AND conrelid = 'features'::regclass
    ) THEN
        ALTER TABLE features
        ADD CONSTRAINT features_have_predictions
        FOREIGN KEY (symbol, session)
        REFERENCES predictions (symbol, session)
        DEFERRABLE INITIALLY DEFERRED;
    END IF;
END
$$;
-- The metrics exporter reads them
GRANT SELECT (symbol, session) ON features TO PUBLIC;
-- To whoever may connect to the database, such as Grafana
GRANT SELECT ON predictions TO PUBLIC;
CREATE TABLE IF NOT EXISTS sessions (
    session date PRIMARY KEY,
    next_session date NOT NULL CHECK (next_session > session)
);
GRANT SELECT ON sessions TO PUBLIC;
"""


class MaterializeError(Exception):
    """A session cannot be copied into the online store."""


def latest_features(source: str) -> tuple[date, pd.DataFrame]:
    """Features of the latest session, only for the symbols that session predicted."""
    filesystem, root = open_source(source)
    available = _sessions(filesystem, root)
    if not available:
        raise MaterializeError(f"source {root} has no session")
    day = available[-1]
    return day, session_features(filesystem, root, day)


def session_features(filesystem: FileSystem, root: str, day: date) -> pd.DataFrame:
    """Features of one session, only for the symbols that session predicted."""
    folder = f"{root}/{day.isoformat()}"
    predictions = read_table(filesystem, f"{folder}/predictions.parquet", day)
    # The file holds every earlier session; only this date is needed
    features = read_table(
        filesystem, f"{folder}/features.parquet", day, filters=[("date", "==", day)]
    )
    predicted = [str(symbol) for symbol in predictions["symbol"]]
    if not predicted:
        raise MaterializeError(f"{day}: no symbols")
    _require_features(day, predicted, [str(symbol) for symbol in features["symbol"]])
    names = ["symbol", "date", *[name for name in features.columns if name not in _INDEX]]
    kept = features.loc[features["symbol"].astype(str).isin(predicted), names]
    return kept.reset_index(drop=True)


def materialize(
    source: str,
    connection: Connection[Any],
    session: date | None,
    next_session: date | None = None,
) -> list[date]:
    """Load the session asked for, then those the online store is missing.

    The connection must be in autocommit mode.
    """
    if next_session is not None and (session is None or next_session <= session):
        raise MaterializeError(f"next session {next_session} is not later than {session}")
    filesystem, root = open_source(source)
    available = _sessions(filesystem, root)
    if session is not None and session not in available:
        raise MaterializeError(f"source has no session {session}")
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(_TABLES)
    loaded_already = {
        row[0] for row in connection.execute("SELECT DISTINCT session FROM predictions")
    }
    missing = [day for day in available if day not in loaded_already]
    # Asked session first: a broken older one must not keep it out of the store
    todo = missing
    if session is not None:
        todo = [session, *[day for day in missing if day != session]]
    if not todo:
        logger.info("nothing to materialize")
        return []
    loaded: list[date] = []
    for day in todo:
        # Missing sessions are filled in without a next session of their own
        following = next_session if day == session else None
        _load(filesystem, root, connection, day, following)
        loaded.append(day)
    return loaded


def open_source(source: str) -> tuple[FileSystem, str]:
    if source.startswith("s3://"):
        parsed = urlparse(source)
        endpoint = os.environ.get("AWS_ENDPOINT_URL_S3")
        if not endpoint:
            raise MaterializeError("AWS_ENDPOINT_URL_S3 is not set")
        location = urlparse(endpoint)
        if location.scheme not in {"http", "https"} or not location.netloc:
            raise MaterializeError(f"AWS_ENDPOINT_URL_S3 must be an http(s) URL, not {endpoint}")
        # Otherwise the library first asks for the region of an EC2 machine, for eight seconds
        os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
        filesystem: FileSystem = S3FileSystem(
            region="auto",
            scheme=location.scheme,
            endpoint_override=location.netloc,
        )
        root = parsed.netloc + parsed.path.rstrip("/")
        return filesystem, root
    if "://" in source:
        raise MaterializeError(f"source must be s3:// or a folder, not {source}")
    return LocalFileSystem(), str(Path(source).resolve())


def _sessions(filesystem: FileSystem, root: str) -> list[date]:
    try:
        infos = filesystem.get_file_info(FileSelector(root, recursive=True))
    except FileNotFoundError as error:
        raise MaterializeError(f"source {root} does not exist") from error
    # S3 has no real folders: a session is the prefix of its predictions.parquet
    prefix = root.rstrip("/") + "/"
    found: list[date] = []
    for info in infos:
        if info.type != FileType.File or not info.path.startswith(prefix):
            continue
        parts = info.path[len(prefix) :].split("/")
        if len(parts) != 2 or parts[1] != "predictions.parquet":
            continue
        try:
            found.append(date.fromisoformat(parts[0]))
        except ValueError:
            continue
    return sorted(found)


def _load(
    filesystem: FileSystem,
    root: str,
    connection: Connection[Any],
    day: date,
    next_session: date | None = None,
) -> None:
    folder = f"{root}/{day.isoformat()}"
    predictions = read_table(filesystem, f"{folder}/predictions.parquet", day)
    # The file holds every earlier session; only this date is needed
    features = read_table(
        filesystem, f"{folder}/features.parquet", day, filters=[("date", "==", day)]
    )
    feature_rows, prediction_rows = _checked(
        day, _records(predictions), _records(features), list(features.columns)
    )
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute("DELETE FROM features WHERE session = %s", (day,))
        connection.execute("DELETE FROM predictions WHERE session = %s", (day,))
        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO features (symbol, session, features) VALUES (%s, %s, %s)",
                [(symbol, day, Jsonb(values)) for symbol, values in feature_rows],
            )
            cursor.executemany(
                """
                INSERT INTO predictions (symbol, session, prediction, model_version)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (symbol, day, prediction, version)
                    for symbol, prediction, version in prediction_rows
                ],
            )
        if next_session is not None:
            connection.execute(
                """
                INSERT INTO sessions (session, next_session) VALUES (%s, %s)
                ON CONFLICT (session) DO UPDATE SET next_session = EXCLUDED.next_session
                """,
                (day, next_session),
            )
    versions = sorted({version for _, _, version in prediction_rows})
    label = "version" if len(versions) == 1 else "versions"
    shown = ", ".join(str(version) for version in versions) or "none"
    logger.info("%s: %d symbols, %s %s", day, len(prediction_rows), label, shown)


def read_table(
    filesystem: FileSystem,
    path: str,
    day: date,
    filters: list[tuple[str, str, date]] | None = None,
) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, filesystem=filesystem, filters=filters)
    except (OSError, pyarrow.ArrowException) as error:
        raise MaterializeError(f"{day}: cannot read {path}: {error}") from error


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(name): value for name, value in row.items()} for row in frame.to_dict("records")]


def _checked(
    day: date,
    predictions: list[dict[str, Any]],
    features: list[dict[str, Any]],
    columns: list[str],
) -> tuple[list[tuple[str, dict[str, float]]], list[tuple[str, float, int]]]:
    wrong_date = sorted({str(row["symbol"]) for row in predictions if _day(row["date"]) != day})
    if wrong_date:
        raise MaterializeError(f"{day}: prediction date differs for {', '.join(wrong_date)}")
    predicted = [str(row["symbol"]) for row in predictions]
    if duplicates := _duplicates(predicted):
        raise MaterializeError(f"{day}: duplicate symbols {', '.join(duplicates)}")
    featured = [str(row["symbol"]) for row in features]
    if duplicates := _duplicates(featured):
        raise MaterializeError(f"{day}: duplicate symbols {', '.join(duplicates)}")
    by_symbol = {str(row["symbol"]): row for row in features}
    _require_features(day, predicted, list(by_symbol))
    names = [name for name in columns if name not in _INDEX]
    bad: list[str] = []
    feature_rows: list[tuple[str, dict[str, float]]] = []
    prediction_rows: list[tuple[str, float, int]] = []
    for row in predictions:
        symbol = str(row["symbol"])
        prediction = _finite(row["prediction"])
        values = {name: _finite(by_symbol[symbol][name]) for name in names}
        if prediction is None or any(value is None for value in values.values()):
            bad.append(symbol)
            continue
        feature_rows.append(
            (symbol, {name: value for name, value in values.items() if value is not None})
        )
        prediction_rows.append((symbol, prediction, int(row["model_version"])))
    if bad:
        raise MaterializeError(f"{day}: non-finite values for {', '.join(sorted(bad))}")
    return feature_rows, prediction_rows


def _require_features(day: date, predicted: list[str], featured: list[str]) -> None:
    if missing := sorted(set(predicted) - set(featured)):
        shown = ", ".join(missing[:5])
        more = f", and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise MaterializeError(f"{day}: no features for {shown}{more}")


def _duplicates(symbols: list[str]) -> list[str]:
    return sorted(symbol for symbol, count in Counter(symbols).items() if count > 1)


def _finite(value: object) -> float | None:
    # Parquet stores a NaN written by pandas as null
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _day(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise MaterializeError(f"not a date: {value}")
