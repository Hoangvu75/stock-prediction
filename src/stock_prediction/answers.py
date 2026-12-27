"""Copy the answers of the API to object storage, and compare them with the pipeline."""

import itertools
import logging
import re
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd
from psycopg import Connection, sql
from pyarrow.fs import (  # type: ignore[import-untyped]
    FileSelector,
    FileSystem,
    FileType,
    LocalFileSystem,
)

from stock_prediction.online import LOCK, MaterializeError, open_source, session_features

logger = logging.getLogger(__name__)

# The last digits of a sum depend on its order
TOLERANCE = 1e-9
_COLUMNS = ["id", "answered_at", "symbol", "session", "prediction", "model_version"]
_DAY_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.parquet$")
_CHECKS = """
CREATE TABLE IF NOT EXISTS answer_checks (
    symbol text, session date, model_version integer,
    answers integer NOT NULL,
    different integer NOT NULL,
    lowest double precision NOT NULL, highest double precision NOT NULL,
    expected double precision,
    first_different timestamptz, last_different timestamptz,
    PRIMARY KEY (symbol, session, model_version)
);
GRANT SELECT ON answer_checks TO PUBLIC;
"""
_INSERT = """
INSERT INTO answer_checks (
    symbol, session, model_version, answers, different,
    lowest, highest, expected, first_different, last_different
)
VALUES (
    %(symbol)s, %(session)s, %(model_version)s, %(answers)s, %(different)s,
    %(lowest)s, %(highest)s, %(expected)s, %(first_different)s, %(last_different)s
)
"""


def save(destination: str, connection: Connection[Any], schema: str = "api") -> None:
    """Copy the log to one parquet file per UTC day of answered_at."""
    if not _logged(connection, schema):
        logger.info("the API has not answered yet")
        return
    filesystem, root = open_source(destination)
    saved = _saved_days(filesystem, root)
    rows = _since(connection, schema, saved[-1] if saved else None)
    if rows.empty:
        logger.info("no new answers")
        return
    if isinstance(filesystem, LocalFileSystem):
        Path(root).mkdir(parents=True, exist_ok=True)
    written = False
    days = rows["answered_at"].dt.date
    for day in sorted(set(days)):
        of_day = rows.loc[days == day, _COLUMNS]
        if _write_day(filesystem, root, day, of_day):
            written = True
    if not written:
        logger.info("no new answers")


def check(source: str, connection: Connection[Any], schema: str = "api") -> None:
    """Answer every logged question again and store where the API differed."""
    if not _logged(connection, schema):
        logger.info("the API has not answered yet")
        return
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(_CHECKS)
    todo = _unchecked(connection, schema)
    if not todo:
        logger.info("no new answers")
        return
    from stock_prediction.registry import predict_with

    filesystem, root = open_source(source)
    for session, pairs in itertools.groupby(todo, key=lambda pair: pair[0]):
        try:
            features = session_features(filesystem, root, session)
        except MaterializeError as error:
            logger.warning("%s", error)
            continue
        for _, version in pairs:
            _check_pair(connection, schema, session, version, predict_with(version, features))


def _logged(connection: Connection[Any], schema: str) -> bool:
    found = connection.execute("SELECT to_regclass(%s)", (f"{schema}.prediction_log",)).fetchone()
    return found is not None and found[0] is not None


def _log(schema: str) -> sql.Identifier:
    return sql.Identifier(schema, "prediction_log")


def _saved_days(filesystem: FileSystem, root: str) -> list[date]:
    infos = filesystem.get_file_info(FileSelector(root, allow_not_found=True))
    found: list[date] = []
    for info in infos:
        if info.type != FileType.File:
            continue
        match = _DAY_FILE.fullmatch(info.base_name)
        if match is None:
            continue
        try:
            found.append(date.fromisoformat(match.group(1)))
        except ValueError:
            continue
    return sorted(found)


def _since(connection: Connection[Any], schema: str, newest: date | None) -> pd.DataFrame:
    query = sql.SQL(
        "SELECT id, answered_at, symbol, session, prediction, model_version FROM {}"
    ).format(_log(schema))
    if newest is None:
        rows = connection.execute(query + sql.SQL(" ORDER BY answered_at, id")).fetchall()
    else:
        start = datetime.combine(newest, time.min, tzinfo=UTC)
        rows = connection.execute(
            query + sql.SQL(" WHERE answered_at >= %s ORDER BY answered_at, id"),
            (start,),
        ).fetchall()
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    frame["answered_at"] = pd.to_datetime(frame["answered_at"], utc=True)
    return frame


def _path(root: str, day: date) -> str:
    return f"{root}/{day.isoformat()}.parquet"


def _keys(frame: pd.DataFrame) -> set[tuple[pd.Timestamp, int]]:
    return {
        (stamp, int(identity))
        for stamp, identity in zip(frame["answered_at"], frame["id"], strict=True)
    }


def _write_day(filesystem: FileSystem, root: str, day: date, rows: pd.DataFrame) -> bool:
    path = _path(root, day)
    if filesystem.get_file_info(path).type == FileType.NotFound:
        added = rows
        held = pd.DataFrame(columns=_COLUMNS)
    else:
        held = pd.read_parquet(path, filesystem=filesystem)
        known = _keys(held)
        keep = [
            (stamp, int(identity)) not in known
            for stamp, identity in zip(rows["answered_at"], rows["id"], strict=True)
        ]
        added = rows.loc[keep]
        if added.empty:
            return False
    out = added if held.empty else pd.concat([held[_COLUMNS], added], ignore_index=True)
    out = out.sort_values(["answered_at", "id"], kind="mergesort").reset_index(drop=True)
    out.to_parquet(path, filesystem=filesystem, index=False)
    logger.info("%s: %d new answers, %d in the file", day, len(added), len(out))
    return True


def _unchecked(connection: Connection[Any], schema: str) -> list[tuple[date, int]]:
    logged = connection.execute(
        sql.SQL(
            """
            SELECT session, model_version, count(*)
            FROM {}
            GROUP BY session, model_version
            """
        ).format(_log(schema))
    ).fetchall()
    checked = {
        (row[0], int(row[1])): int(row[2])
        for row in connection.execute(
            """
            SELECT session, model_version, sum(answers)
            FROM answer_checks
            GROUP BY session, model_version
            """
        )
    }
    todo = [
        (session, int(version))
        for session, version, count in logged
        if checked.get((session, int(version))) != int(count)
    ]
    return sorted(todo)


def _check_pair(
    connection: Connection[Any],
    schema: str,
    session: date,
    version: int,
    predicted: pd.DataFrame,
) -> None:
    rows = connection.execute(
        sql.SQL(
            """
            SELECT symbol, answered_at, prediction
            FROM {}
            WHERE session = %s AND model_version = %s
            """
        ).format(_log(schema)),
        (session, version),
    ).fetchall()
    answers = pd.DataFrame(rows, columns=["symbol", "answered_at", "prediction"])
    expected = {
        str(symbol): float(value)
        for symbol, value in zip(predicted["symbol"], predicted["prediction"], strict=True)
    }
    counted = _count(answers, expected, session, version)
    _store(connection, session, version, counted)
    _report(session, version, counted)


def _count(
    answers: pd.DataFrame, expected: dict[str, float], session: date, version: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, group in answers.groupby("symbol", sort=True):
        name = str(symbol)
        want = expected.get(name)
        values = group["prediction"].astype(float)
        if want is None:
            differs = pd.Series(True, index=group.index)
        else:
            differs = (values - want).abs() > TOLERANCE
        when = group.loc[differs, "answered_at"]
        rows.append(
            {
                "symbol": name,
                "session": session,
                "model_version": version,
                "answers": len(group),
                "different": int(differs.sum()),
                "lowest": float(values.min()),
                "highest": float(values.max()),
                "expected": want,
                "first_different": None if when.empty else when.min(),
                "last_different": None if when.empty else when.max(),
            }
        )
    return rows


def _store(
    connection: Connection[Any], session: date, version: int, counted: list[dict[str, Any]]
) -> None:
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(
            "DELETE FROM answer_checks WHERE session = %s AND model_version = %s",
            (session, version),
        )
        with connection.cursor() as cursor:
            cursor.executemany(_INSERT, counted)


def _report(session: date, version: int, counted: list[dict[str, Any]]) -> None:
    total = sum(int(row["answers"]) for row in counted)
    different = sum(int(row["different"]) for row in counted)
    if different:
        logger.info("%s  version %d  %d answers, %d different", session, version, total, different)
    else:
        logger.info(
            "%s  version %d  %d answers, all as the pipeline computes", session, version, total
        )
    for row in counted:
        if row["different"] == 0:
            continue
        logger.warning(
            "%s %s version %d: %d of %d answers are different, %s instead of %s",
            row["symbol"],
            session,
            version,
            int(row["different"]),
            int(row["answers"]),
            _span(float(row["lowest"]), float(row["highest"])),
            "nothing" if row["expected"] is None else _percent(float(row["expected"])),
        )


def _percent(value: float) -> str:
    return f"{value:+.2%}"


def _span(lowest: float, highest: float) -> str:
    if lowest == highest:
        return _percent(lowest)
    return f"{_percent(lowest)} to {_percent(highest)}"
