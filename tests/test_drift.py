import logging
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg import sql
from scipy.stats import wasserstein_distance

from stock_prediction import drift, online, registry

SESSIONS = 60
STOCKS = 12
FEATURES = ("ret_5", "ret_60", "market_ret_1")
MARKET = "market_ret_1"


def reference_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-02", periods=SESSIONS)
    symbols = [f"S{index:02d}" for index in range(STOCKS)]
    rows = []
    for day in days:
        market = float(rng.normal(0, 0.01))
        for symbol in symbols:
            rows.append(
                {
                    "symbol": symbol,
                    "date": day,
                    "ret_5": float(rng.normal(0, 0.03)),
                    "ret_60": float(rng.normal(0, 0.08)),
                    "market_ret_1": market,
                    "day_of_week": float(day.day_of_week),
                    "month": float(day.month),
                }
            )
    return pd.DataFrame(rows)


def session_of(reference: pd.DataFrame, day: pd.Timestamp | None = None) -> pd.DataFrame:
    chosen = reference["date"].max() if day is None else day
    return reference.loc[reference["date"] == chosen].reset_index(drop=True)


def usual_session(reference: pd.DataFrame, normal: drift.Normal) -> pd.DataFrame:
    for _, rows in reference.groupby("date", sort=True):
        compared = normal.compare(rows)
        if (compared["verdict"] == "usual").all():
            return rows.reset_index(drop=True)
    raise AssertionError("no usual session in the reference")


def write_day(root: Path, day: date, session: pd.DataFrame, version: int) -> None:
    folder = root / day.isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    features = session.copy()
    features["date"] = pd.Timestamp(day)
    earlier = features.assign(date=pd.Timestamp(day) - pd.Timedelta(days=1), ret_5=-1.0)
    pd.concat([earlier, features], ignore_index=True).to_parquet(folder / "features.parquet")
    pd.DataFrame(
        {
            "date": pd.Timestamp(day),
            "symbol": list(session["symbol"]),
            "prediction": 0.01,
            "model_version": version,
        }
    ).to_parquet(folder / "predictions.parquet")


def store_predictions(
    db: psycopg.Connection[tuple[object, ...]], rows: list[tuple[str, date, int]]
) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            symbol text, session date, prediction double precision NOT NULL,
            model_version integer NOT NULL, PRIMARY KEY (symbol, session)
        )
        """
    )
    db.execute("DELETE FROM predictions")
    with db.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO predictions (symbol, session, prediction, model_version)
            VALUES (%s, %s, 0.01, %s)
            """,
            rows,
        )


def stored(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return list(
        db.execute(
            """
            SELECT session, feature, model_version, verdict
            FROM drift
            ORDER BY session, feature
            """
        )
    )


def fake_learned(
    monkeypatch: pytest.MonkeyPatch, reference: pd.DataFrame, missing: set[int] | None = None
) -> list[int]:
    seen: list[int] = []
    absent = missing or set()

    def learned_from(version: int) -> pd.DataFrame:
        seen.append(version)
        if version in absent:
            raise registry.NoReferenceError(
                "The run of this version has no copy of the data it learned from."
            )
        return reference

    monkeypatch.setattr(registry, "learned_from", learned_from)
    return seen


def test_distance_matches_wasserstein_within_two_percent() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal)
    compared = normal.compare(session).set_index("feature")
    for name in FEATURES:
        scale = float(np.std(reference[name].to_numpy(dtype=float), ddof=0))
        expected = wasserstein_distance(session[name], reference[name]) / scale
        assert compared.loc[name, "distance"] == pytest.approx(expected, rel=0.02)


def test_a_usual_session_is_usual_and_limits_are_exact() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal)
    compared = normal.compare(session)
    assert list(compared["verdict"]) == ["usual"] * len(FEATURES)
    assert list(compared["feature"]) == list(FEATURES)

    distances: dict[str, list[float]] = {name: [] for name in FEATURES}
    spreads: dict[str, list[float]] = {name: [] for name in FEATURES}
    for _, rows in reference.groupby("date"):
        one = normal.compare(rows).set_index("feature")
        for name in FEATURES:
            distance = one.loc[name, "distance"]
            spread = one.loc[name, "spread"]
            assert isinstance(distance, float)
            assert isinstance(spread, float)
            distances[name].append(distance)
            spreads[name].append(spread)
    limits = compared.set_index("feature")
    for name in FEATURES:
        assert limits.loc[name, "distance_limit"] == pytest.approx(
            float(np.quantile(distances[name], 0.999))
        )
        assert limits.loc[name, "spread_limit"] == pytest.approx(min(spreads[name]) / 2)
        assert limits.loc[name, "learned_median"] == pytest.approx(float(reference[name].median()))


def test_one_feature_times_a_hundred_is_far_only_for_that_feature() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal).copy()
    session["ret_5"] = session["ret_5"] * 100
    compared = normal.compare(session).set_index("feature")
    assert compared.loc["ret_5", "verdict"] == "far"
    assert compared.loc["ret_60", "verdict"] == "usual"
    assert compared.loc[MARKET, "verdict"] == "usual"


def test_one_feature_set_to_zero_is_flat_only_for_that_feature() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal).copy()
    session["ret_5"] = 0.0
    compared = normal.compare(session).set_index("feature")
    assert compared.loc["ret_5", "verdict"] == "flat"
    assert compared.loc["ret_60", "verdict"] == "usual"
    assert compared.loc[MARKET, "verdict"] != "flat"


def test_the_market_feature_is_never_flat() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal).copy()
    assert normal.compare(session).set_index("feature").loc[MARKET, "verdict"] != "flat"
    session[MARKET] = 0.0
    compared = normal.compare(session).set_index("feature")
    assert compared.loc[MARKET, "spread"] == 0.0
    assert compared.loc[MARKET, "verdict"] != "flat"
    assert compared.loc[MARKET, "spread_limit"] == 0.0


def test_the_rounding_error_of_equal_values_is_not_spread() -> None:
    reference = reference_frame()
    # Twelve times 0.1 has a standard deviation of 1e-17, twelve times 0 has none
    reference[MARKET] = np.where(reference["date"].dt.day % 2 == 0, 0.1, 0.7)
    assert reference.groupby("date")[MARKET].agg(lambda values: np.std(values.to_numpy())).min() > 0
    session = session_of(reference).assign(**{MARKET: 0.0})
    compared = drift.Normal.of(reference).compare(session).set_index("feature")
    assert compared.loc[MARKET, "verdict"] != "flat"


def test_a_feature_that_was_always_the_same_is_far_once_it_changes() -> None:
    reference = reference_frame().assign(ret_5=0.0)
    normal = drift.Normal.of(reference)
    session = session_of(reference)
    assert normal.compare(session).set_index("feature").loc["ret_5", "verdict"] == "usual"
    changed = normal.compare(session.assign(ret_5=0.5)).set_index("feature")
    assert changed.loc["ret_5", "verdict"] == "far"
    assert changed.loc["ret_5", "distance"] == pytest.approx(0.5)


def test_the_same_fault_on_the_reference_finds_nothing() -> None:
    reference = reference_frame()
    session = usual_session(reference, drift.Normal.of(reference)).copy()
    session["ret_5"] = session["ret_5"] * 100
    assert (
        drift.Normal.of(reference).compare(session).set_index("feature").loc["ret_5", "verdict"]
        == "far"
    )
    faulty = reference.copy()
    faulty["ret_5"] = faulty["ret_5"] * 100
    compared = drift.Normal.of(faulty).compare(session)
    assert list(compared["verdict"]) == ["usual"] * len(FEATURES)


def test_day_of_week_and_month_are_not_compared() -> None:
    reference = reference_frame()
    compared = drift.Normal.of(reference).compare(session_of(reference))
    assert "day_of_week" not in set(compared["feature"])
    assert "month" not in set(compared["feature"])


def test_missing_empty_and_nan_name_the_problem() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = session_of(reference)
    with pytest.raises(drift.DriftError, match="ret_60"):
        normal.compare(session.drop(columns="ret_60"))
    with pytest.raises(drift.DriftError, match="no rows"):
        normal.compare(session.iloc[0:0])
    broken = session.copy()
    broken.loc[0, "ret_5"] = np.nan
    with pytest.raises(drift.DriftError, match="ret_5"):
        normal.compare(broken)


def test_the_table_puts_the_farthest_feature_first() -> None:
    reference = reference_frame()
    normal = drift.Normal.of(reference)
    session = usual_session(reference, normal).copy()
    session["ret_5"] = session["ret_5"] * 100
    text = drift.as_table(normal.compare(session))
    lines = [line for line in text.splitlines() if line.strip()]
    assert "usual limit" in lines[0]
    assert lines[1].split()[0] == "ret_5"
    assert "far" in lines[1]


def prepare_store(
    db: psycopg.Connection[tuple[object, ...]],
    root: Path,
    reference: pd.DataFrame,
    days: list[tuple[date, int]],
) -> None:
    rows: list[tuple[str, date, int]] = []
    for day, version in days:
        session = session_of(reference, pd.Timestamp(day))
        write_day(root, day, session, version)
        rows.extend((str(symbol), day, version) for symbol in session["symbol"])
    store_predictions(db, rows)


def test_check_writes_rows_and_a_second_run_only_rechecks_the_newest(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    prepare_store(db, tmp_path, reference, [(first, 8), (second, 8)])
    seen = fake_learned(monkeypatch, reference)
    loaded: list[date] = []
    real = online.session_features

    def spy(filesystem: Any, root: str, day: date) -> pd.DataFrame:
        loaded.append(day)
        return real(filesystem, root, day)

    monkeypatch.setattr(online, "session_features", spy)
    monkeypatch.setattr(drift, "session_features", spy)

    drift.check(str(tmp_path), db)

    rows = stored(db)
    assert {row[0] for row in rows} == {first, second}
    assert {row[1] for row in rows} == set(FEATURES)
    assert {row[2] for row in rows} == {8}
    assert loaded == [first, second]
    assert seen == [8]
    assert f"{first}: {len(FEATURES)} features compared with version 8" in caplog.text
    caplog.clear()
    loaded.clear()
    seen.clear()

    drift.check(str(tmp_path), db)

    assert loaded == [second]
    assert seen == [8]
    assert stored(db) == rows


def test_a_changed_version_is_checked_again(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    prepare_store(db, tmp_path, reference, [(first, 8), (second, 8)])
    fake_learned(monkeypatch, reference)
    drift.check(str(tmp_path), db)
    db.execute("UPDATE predictions SET model_version = 9 WHERE session = %s", (first,))
    write_day(tmp_path, first, session_of(reference, pd.Timestamp(first)), 9)

    drift.check(str(tmp_path), db)

    versions: set[tuple[object, int]] = set()
    for session, version in db.execute("SELECT DISTINCT session, model_version FROM drift"):
        assert isinstance(version, int)
        versions.add((session, version))
    assert (first, 9) in versions
    assert (second, 8) in versions
    assert (first, 8) not in versions


def test_an_old_session_without_a_reference_warns_and_goes_on(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    prepare_store(db, tmp_path, reference, [(first, 1), (second, 8)])
    fake_learned(monkeypatch, reference, missing={1})

    drift.check(str(tmp_path), db)

    assert f"{first}:" in caplog.text
    assert "no copy of the data it learned from" in caplog.text
    assert {row[0] for row in stored(db)} == {second}


def test_the_newest_session_raises_after_the_others_are_written(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    prepare_store(db, tmp_path, reference, [(first, 8), (second, 1)])
    fake_learned(monkeypatch, reference, missing={1})

    with pytest.raises(registry.NoReferenceError, match="no copy of the data"):
        drift.check(str(tmp_path), db)

    assert {row[0] for row in stored(db)} == {first}


def test_no_predictions_table_is_not_an_error(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    drift.check(str(tmp_path), db)

    assert "no predictions yet" in caplog.text
    assert db.execute("SELECT to_regclass('drift')").fetchone() == (None,)


def test_another_role_can_select_the_drift_table(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = reference_frame()
    day = date(2026, 1, 2)
    prepare_store(db, tmp_path, reference, [(day, 8)])
    fake_learned(monkeypatch, reference)
    drift.check(str(tmp_path), db)
    schema = db.execute("SELECT current_schema()").fetchone()
    assert schema is not None and isinstance(schema[0], str)
    role = "r" + uuid4().hex
    db.execute(sql.SQL("CREATE ROLE {}").format(sql.Identifier(role)))
    db.execute(
        sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
            sql.Identifier(schema[0]), sql.Identifier(role)
        )
    )
    try:
        db.execute(sql.SQL("SET ROLE {}").format(sql.Identifier(role)))
        count = db.execute("SELECT count(*) FROM drift").fetchone()
        assert count is not None and isinstance(count[0], int)
        assert count[0] == len(FEATURES)
    finally:
        db.execute("RESET ROLE")
        db.execute(
            sql.SQL("REVOKE USAGE ON SCHEMA {} FROM {}").format(
                sql.Identifier(schema[0]), sql.Identifier(role)
            )
        )
        db.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_export_writes_the_session_the_comparison_and_the_reference_once(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    store = tmp_path / "store"
    export = tmp_path / "export"
    prepare_store(db, store, reference, [(first, 8), (second, 8)])
    fake_learned(monkeypatch, reference)

    drift.check(str(store), db, export)

    for day in (first, second):
        session = pd.read_parquet(export / day.isoformat() / "session.parquet")
        compared = pd.read_parquet(export / day.isoformat() / "compared.parquet")
        assert list(session.columns) == ["symbol", *FEATURES]
        assert "date" not in session.columns
        assert "day_of_week" not in session.columns
        assert list(compared["feature"]) == list(FEATURES)
        assert set(compared["model_version"]) == {8}
        assert "verdict" in compared.columns
    learned = pd.read_parquet(export / "references" / "8.parquet")
    assert list(learned.columns) == ["symbol", "date", *FEATURES]
    assert len(learned) == len(reference)
    assert {path.name for path in (export / "references").iterdir()} == {"8.parquet"}


def test_a_session_that_could_not_be_compared_exports_nothing(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = reference_frame()
    first, second = date(2026, 1, 2), date(2026, 1, 5)
    store = tmp_path / "store"
    export = tmp_path / "export"
    prepare_store(db, store, reference, [(first, 1), (second, 8)])
    fake_learned(monkeypatch, reference, missing={1})

    drift.check(str(store), db, export)

    assert not (export / first.isoformat()).exists()
    assert (export / second.isoformat() / "session.parquet").is_file()
    assert (export / "references" / "8.parquet").is_file()
    assert not (export / "references" / "1.parquet").exists()
