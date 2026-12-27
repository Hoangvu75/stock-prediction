"""Compare the features of a session with the frozen copy of what the model learned from.

The reference is that copy, never features computed again today: with a fault in
features.py both sides would then be wrong in the same way and agree.
"""

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from psycopg import Connection

from stock_prediction.data.ingest import write_atomically
from stock_prediction.online import LOCK, MaterializeError, open_source, session_features

logger = logging.getLogger(__name__)

# Same for every stock of a session, and known before the session starts
IGNORED = ("day_of_week", "month")
_GRID = 1000
_LEVELS = (np.arange(_GRID) + 0.5) / _GRID
_INDEX = {"symbol", "date"}
_COMPARED = [
    "feature",
    "distance",
    "distance_limit",
    "spread",
    "spread_limit",
    "median",
    "learned_median",
    "verdict",
]
_TABLE = """
CREATE TABLE IF NOT EXISTS drift (
    session date NOT NULL,
    feature text NOT NULL,
    model_version integer NOT NULL,
    distance double precision NOT NULL,
    distance_limit double precision NOT NULL,
    spread double precision NOT NULL,
    spread_limit double precision NOT NULL,
    median double precision NOT NULL,
    learned_median double precision NOT NULL,
    verdict text NOT NULL,
    PRIMARY KEY (session, feature)
);
GRANT SELECT ON drift TO PUBLIC;
"""
_INSERT = """
INSERT INTO drift (
    session, feature, model_version, distance, distance_limit,
    spread, spread_limit, median, learned_median, verdict
)
VALUES (
    %(session)s, %(feature)s, %(model_version)s, %(distance)s, %(distance_limit)s,
    %(spread)s, %(spread_limit)s, %(median)s, %(learned_median)s, %(verdict)s
)
"""


class DriftError(Exception):
    """A session cannot be compared with what the model learned from."""


@dataclass(frozen=True)
class Normal:
    """What is usual for the sessions of a reference."""

    features: tuple[str, ...]
    scale: np.ndarray
    quantiles: np.ndarray
    distance_limit: np.ndarray
    spread_limit: np.ndarray
    learned_median: np.ndarray

    @classmethod
    def of(cls, reference: pd.DataFrame) -> "Normal":
        features = tuple(
            name for name in reference.columns if name not in _INDEX and name not in IGNORED
        )
        values = reference.loc[:, list(features)].to_numpy(dtype=float)
        scale = np.std(values, axis=0, ddof=0)
        scale = np.where(scale == 0.0, 1.0, scale)
        quantiles = np.quantile(values, _LEVELS, axis=0, method="inverted_cdf")
        learned_median = np.median(values, axis=0)
        distances: list[np.ndarray] = []
        spreads: list[np.ndarray] = []
        for _, rows in reference.groupby("date", sort=False):
            session = rows.loc[:, list(features)].to_numpy(dtype=float)
            distances.append(_distance(session, quantiles, scale))
            spreads.append(_spread(session, scale))
        distance_limit = np.quantile(np.stack(distances), 0.999, axis=0)
        spread_limit = np.min(np.stack(spreads), axis=0) / 2
        return cls(features, scale, quantiles, distance_limit, spread_limit, learned_median)

    def compare(self, session: pd.DataFrame) -> pd.DataFrame:
        """One row per feature of the reference, in the order of its columns."""
        if session.empty:
            raise DriftError("the session has no rows")
        if missing := [name for name in self.features if name not in session.columns]:
            raise DriftError(f"the session lacks {', '.join(missing)}")
        values = session.loc[:, list(self.features)].to_numpy(dtype=float)
        if bad := [
            name
            for name, column in zip(self.features, values.T, strict=True)
            if not np.isfinite(column).all()
        ]:
            raise DriftError(f"non-finite values in {', '.join(bad)}")
        distance = _distance(values, self.quantiles, self.scale)
        spread = _spread(values, self.scale)
        median = np.median(values, axis=0)
        rows = []
        for index, name in enumerate(self.features):
            if spread[index] < self.spread_limit[index]:
                verdict = "flat"
            elif distance[index] > self.distance_limit[index]:
                verdict = "far"
            else:
                verdict = "usual"
            rows.append(
                {
                    "feature": name,
                    "distance": float(distance[index]),
                    "distance_limit": float(self.distance_limit[index]),
                    "spread": float(spread[index]),
                    "spread_limit": float(self.spread_limit[index]),
                    "median": float(median[index]),
                    "learned_median": float(self.learned_median[index]),
                    "verdict": verdict,
                }
            )
        return pd.DataFrame(rows, columns=_COMPARED)


def as_table(compared: pd.DataFrame) -> str:
    """The comparison as text, farthest from its usual limit first."""
    ratio = compared["distance"] / compared["distance_limit"]
    ordered = compared.assign(ratio=ratio).sort_values("ratio", ascending=False, kind="mergesort")
    shown = ordered.rename(columns={"distance_limit": "usual limit", "learned_median": "learned"})
    shown = shown.loc[:, ["feature", "distance", "usual limit", "median", "learned", "verdict"]]
    return shown.to_string(index=False, float_format=lambda value: f"{value:.3f}")


def export_session(
    folder: Path,
    session: date,
    version: int,
    features: pd.DataFrame,
    compared: pd.DataFrame,
    reference: pd.DataFrame,
) -> None:
    """Write what a drawing of this session needs. The reference of a version is written once."""
    names = [str(name) for name in compared["feature"]]
    session_dir = folder / session.isoformat()
    write_atomically(features.loc[:, ["symbol", *names]], session_dir / "session.parquet")
    write_atomically(
        compared.assign(model_version=version),
        session_dir / "compared.parquet",
    )
    stored = folder / "references" / f"{version}.parquet"
    if not stored.exists():
        write_atomically(reference.loc[:, ["symbol", "date", *names]], stored)


def check(source: str, connection: Connection[Any], export: Path | None = None) -> None:
    """Compare each new session, and always the newest, with what its version learned from."""
    from stock_prediction.registry import NoReferenceError, learned_from

    pairs = _predicted(connection)
    if not pairs:
        logger.info("no predictions yet")
        return
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(_TABLE)
    newest = max(session for session, _ in pairs)
    checked = _checked(connection)
    todo = sorted(pair for pair in pairs if pair not in checked or pair[0] == newest)
    filesystem, root = open_source(source)
    references: dict[int, Normal] = {}
    frames: dict[int, pd.DataFrame] = {}
    for session, version in todo:
        try:
            if version not in references:
                frames[version] = learned_from(version)
                references[version] = Normal.of(frames[version])
            features = session_features(filesystem, root, session)
            compared = references[version].compare(features)
        except (MaterializeError, NoReferenceError, DriftError) as error:
            # The newest comes last. A warning alone would not show that the check has stopped.
            if session == newest:
                raise
            logger.warning("%s: %s", session, error)
            continue
        _store(connection, session, version, compared)
        report(session, version, compared)
        if export is not None:
            export_session(export, session, version, features, compared, frames[version])


def report(session: date, version: int, compared: pd.DataFrame) -> None:
    """Log the comparison of one session, and a warning for each unusual feature."""
    unusual = compared.loc[compared["verdict"] != "usual"]
    logger.info(
        "%s: %d features compared with version %d, %d unusual",
        session,
        len(compared),
        version,
        len(unusual),
    )
    for row in unusual.to_dict("records"):
        if row["verdict"] == "flat":
            logger.warning(
                "%s: %s is almost the same for all stocks: spread %.3g, usually at least %.3g",
                session,
                row["feature"],
                row["spread"],
                row["spread_limit"],
            )
        else:
            logger.warning(
                "%s: %s is far from what version %d learned: distance %.3g, usually up to %.3g; "
                "median %.3g, learned %.3g",
                session,
                row["feature"],
                version,
                row["distance"],
                row["distance_limit"],
                row["median"],
                row["learned_median"],
            )


def _session_quantiles(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values, axis=0)
    indexes = np.floor(_LEVELS * len(ordered)).astype(np.intp)
    indexes = np.minimum(indexes, len(ordered) - 1)
    return ordered[indexes]


def _distance(values: np.ndarray, quantiles: np.ndarray, scale: np.ndarray) -> np.ndarray:
    difference = np.abs(_session_quantiles(values) - quantiles)
    distance: np.ndarray = np.mean(difference, axis=0) / scale
    return distance


def _spread(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    spread: np.ndarray = np.round(np.std(values, axis=0, ddof=0) / scale, 9)
    return spread


def _predicted(connection: Connection[Any]) -> list[tuple[date, int]]:
    found = connection.execute("SELECT to_regclass('predictions')").fetchone()
    if found is None or found[0] is None:
        return []
    rows = connection.execute(
        "SELECT DISTINCT session, model_version FROM predictions ORDER BY session, model_version"
    ).fetchall()
    return [(session, int(version)) for session, version in rows]


def _checked(connection: Connection[Any]) -> set[tuple[date, int]]:
    rows = connection.execute("SELECT DISTINCT session, model_version FROM drift").fetchall()
    return {(session, int(version)) for session, version in rows}


def _store(
    connection: Connection[Any], session: date, version: int, compared: pd.DataFrame
) -> None:
    rows = [
        {"session": session, "model_version": version, **{str(name): row[name] for name in row}}
        for row in compared.to_dict("records")
    ]
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute("DELETE FROM drift WHERE session = %s", (session,))
        with connection.cursor() as cursor:
            cursor.executemany(_INSERT, rows)
