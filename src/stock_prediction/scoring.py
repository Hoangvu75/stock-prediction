"""Score stored predictions against the returns that followed, once those returns are known."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from psycopg import Connection

from stock_prediction.evaluation import score
from stock_prediction.online import LOCK
from stock_prediction.target import HORIZON

logger = logging.getLogger(__name__)

# On 2022-2025, a model with a mean of +0.04 was still below zero in 1 of 10 windows of 120
# sessions and in 1 of 4 windows of 60.
ENOUGH_SESSIONS = 120
_OUTCOMES = ["symbol", "session", "actual"]
_SCORES = ["session", "model_version", "symbols", "rank_ic", "mae", "mae_zero", "direction"]

_TABLES = """
CREATE TABLE IF NOT EXISTS outcomes (
    symbol text, session date, actual double precision NOT NULL, PRIMARY KEY (symbol, session)
);
CREATE TABLE IF NOT EXISTS scores (
    session date, model_version integer, symbols integer NOT NULL,
    rank_ic double precision, mae double precision NOT NULL, mae_zero double precision NOT NULL,
    direction double precision, PRIMARY KEY (session, model_version)
);
GRANT SELECT ON outcomes, scores TO PUBLIC;
"""


def answered(predictions: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """The predictions whose answer is known."""
    known = predictions.assign(date=pd.to_datetime(predictions["session"])).merge(
        target[["symbol", "target"]].assign(date=pd.to_datetime(target["date"])),
        on=["symbol", "date"],
        how="inner",
    )
    return known[["symbol", "date", "prediction", "model_version", "target"]]


def unseen(
    known: pd.DataFrame, sessions: pd.DatetimeIndex, learned: Mapping[int, pd.Timestamp]
) -> pd.DataFrame:
    """Without the sessions whose version may have seen the answer, with the warning."""
    # searchsorted: a train_end that is no longer a session still has a place in the order
    learned_at = {version: sessions.searchsorted(end) for version, end in learned.items()}
    ready = sessions.searchsorted(known["date"]) - known["model_version"].map(learned_at) >= HORIZON
    skipped = known.loc[~ready, ["date", "model_version"]].drop_duplicates()
    for day, version in skipped.sort_values(["date", "model_version"]).itertuples(
        index=False, name=None
    ):
        logger.warning(
            "%s: version %d may have seen the answer", pd.Timestamp(day).date(), int(version)
        )
    kept: pd.DataFrame = known.loc[ready]
    return kept


def summarise(known: pd.DataFrame) -> pd.DataFrame:
    """One row per session and version, with the columns of the table scores."""
    counted = (
        known.assign(move=known["target"].abs())
        .groupby(["date", "model_version"], as_index=False)
        .agg(symbols=("symbol", "size"), mae_zero=("move", "mean"))
    )
    scores = score(known, ["date", "model_version"]).merge(counted, on=["date", "model_version"])
    return scores.rename(columns={"date": "session"})[_SCORES]


def score_store(features_dir: Path, connection: Connection[Any]) -> None:
    """Read every prediction, score the sessions whose answer is known, replace both tables."""
    from stock_prediction.registry import learned_until

    predictions = _predictions(connection)
    target = (
        pd.DataFrame(columns=["symbol", "date", "target"])
        if predictions.empty
        else pd.read_parquet(features_dir / "target.parquet")
    )
    known = answered(predictions, target)
    outcomes, scores = pd.DataFrame(), pd.DataFrame()
    if known.empty:
        if predictions.empty:
            logger.info("no predictions yet")
        else:
            oldest = pd.Timestamp(predictions["session"].min()).date()
            logger.info("no answer is known yet; the oldest prediction is of %s", oldest)
    else:
        versions = sorted({int(version) for version in known["model_version"]})
        learned = {version: learned_until(version) for version in versions}
        sessions = pd.DatetimeIndex(pd.to_datetime(target["date"]).unique()).sort_values()
        known = unseen(known, sessions, learned)
        if not known.empty:
            outcomes = known.rename(columns={"date": "session", "target": "actual"})[_OUTCOMES]
            scores = summarise(known)
    _write(connection, outcomes, scores)
    _report(scores)


def _predictions(connection: Connection[Any]) -> pd.DataFrame:
    found = connection.execute("SELECT to_regclass('predictions')").fetchone()
    columns = ["symbol", "session", "prediction", "model_version"]
    if found is None or found[0] is None:
        return pd.DataFrame(columns=columns)
    rows = connection.execute(
        "SELECT symbol, session, prediction, model_version FROM predictions"
    ).fetchall()
    return pd.DataFrame(rows, columns=columns)


def _rows(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
    if frame.empty:
        return []
    ready = frame.assign(session=pd.DatetimeIndex(frame["session"]).date)
    return list(ready.astype(object).where(ready.notna(), None).itertuples(index=False, name=None))


def _write(connection: Connection[Any], outcomes: pd.DataFrame, scores: pd.DataFrame) -> None:
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(_TABLES)
        connection.execute("DELETE FROM outcomes")
        connection.execute("DELETE FROM scores")
        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO outcomes (symbol, session, actual) VALUES (%s, %s, %s)",
                _rows(outcomes),
            )
            cursor.executemany(
                """
                INSERT INTO scores
                    (session, model_version, symbols, rank_ic, mae, mae_zero, direction)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                _rows(scores),
            )


def _report(scores: pd.DataFrame) -> None:
    if scores.empty:
        return
    ordered = scores.sort_values(["session", "model_version"])
    for row in ordered.tail(5).to_dict("records"):
        logger.info(
            "%s  version %d  rank_ic %+.2f  mae %.2f%%, predicting no change %.2f%%  %d stocks",
            pd.Timestamp(row["session"]).date(),
            int(row["model_version"]),
            float(row["rank_ic"]),
            100 * float(row["mae"]),
            100 * float(row["mae_zero"]),
            int(row["symbols"]),
        )
    known = ordered["rank_ic"].dropna()
    if known.empty:
        return
    count = len(known)
    noun = "session" if count == 1 else "sessions"
    line = f"mean rank_ic of {count} {noun}: {float(known.mean()):+.2f}."
    if count < ENOUGH_SESSIONS:
        line += f" Below {ENOUGH_SESSIONS} sessions this is mostly luck."
    logger.info("%s", line)
