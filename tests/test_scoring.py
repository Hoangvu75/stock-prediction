import logging
from datetime import date
from pathlib import Path

import pandas as pd
import psycopg
import pytest

from stock_prediction import online, scoring
from stock_prediction.target import HORIZON

DAYS = pd.bdate_range("2026-12-01", periods=16)
TRAIN_END = DAYS[0]


def store_predictions(
    db: psycopg.Connection[tuple[object, ...]],
    rows: list[tuple[str, date, float, int]],
) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            symbol text,
            session date,
            prediction double precision NOT NULL,
            model_version integer NOT NULL,
            PRIMARY KEY (symbol, session)
        )
        """
    )
    db.execute("DELETE FROM predictions")
    with db.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO predictions (symbol, session, prediction, model_version)
            VALUES (%s, %s, %s, %s)
            """,
            rows,
        )


def write_target(folder: Path, rows: list[tuple[str, pd.Timestamp, float]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Every session, so a position is the index in DAYS
    history = [("ZZZ", day, 0.0) for day in DAYS]
    frame = pd.DataFrame(history + rows, columns=["symbol", "date", "target"])
    frame.to_parquet(folder / "target.parquet")


def scored(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return list(
        db.execute(
            """
            SELECT session, model_version, symbols, rank_ic, mae, mae_zero, direction
            FROM scores ORDER BY session, model_version
            """
        )
    )


def outcomes(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return list(db.execute("SELECT symbol, session, actual FROM outcomes ORDER BY symbol, session"))


@pytest.fixture
def learned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stock_prediction.registry.learned_until", lambda version: TRAIN_END)


def example_rows(day: pd.Timestamp, version: int = 3) -> list[tuple[str, date, float, int]]:
    session = day.date()
    return [
        ("AAA", session, 0.04, version),
        ("BBB", session, -0.01, version),
        ("CCC", session, 0.02, version),
    ]


def example_target(day: pd.Timestamp, ccc: float = 0.05) -> list[tuple[str, pd.Timestamp, float]]:
    return [("AAA", day, 0.01), ("BBB", day, -0.03), ("CCC", day, ccc)]


@pytest.mark.usefixtures("learned")
def test_hand_computed_scores_and_outcomes(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    day = DAYS[HORIZON + 1]
    store_predictions(db, example_rows(day))
    write_target(tmp_path, example_target(day))

    scoring.score_store(tmp_path, db)

    assert outcomes(db) == [
        ("AAA", day.date(), 0.01),
        ("BBB", day.date(), -0.03),
        ("CCC", day.date(), 0.05),
    ]
    row = scored(db)[0]
    assert row[0] == day.date()
    assert row[1] == 3
    assert row[2] == 3
    # ranks of predictions 3,1,2 and of targets 2,1,3: correlation 0.5
    assert row[3] == pytest.approx(0.5)
    assert row[4] == pytest.approx((0.03 + 0.02 + 0.03) / 3)
    assert row[5] == pytest.approx((0.01 + 0.03 + 0.05) / 3)
    assert row[6] == pytest.approx(1.0)
    assert (
        f"{day.date()}  version 3  rank_ic +0.50  mae 2.67%, predicting no change 3.00%  3 stocks"
        in caplog.text
    )
    assert (
        "mean rank_ic of 1 session: +0.50. Below 120 sessions this is mostly luck." in caplog.text
    )


@pytest.mark.usefixtures("learned")
def test_a_session_without_an_answer_is_not_scored(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    known, unknown = DAYS[HORIZON + 1], DAYS[-1]
    store_predictions(db, example_rows(known) + example_rows(unknown))
    # DAYS[-1] is left out of the target calendar
    write_target(tmp_path, example_target(known))
    target = pd.read_parquet(tmp_path / "target.parquet")
    target[target["date"] != unknown].to_parquet(tmp_path / "target.parquet")

    scoring.score_store(tmp_path, db)

    assert [row[0] for row in scored(db)] == [known.date()]
    assert {row[1] for row in outcomes(db)} == {known.date()}


@pytest.mark.usefixtures("learned")
def test_a_partly_known_answer_scores_the_symbols_that_have_one(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    day = DAYS[HORIZON + 1]
    store_predictions(db, example_rows(day))
    write_target(tmp_path, [("AAA", day, 0.01), ("BBB", day, -0.03)])

    scoring.score_store(tmp_path, db)

    assert outcomes(db) == [("AAA", day.date(), 0.01), ("BBB", day.date(), -0.03)]
    row = scored(db)[0]
    assert row[2] == 2
    assert row[3] == pytest.approx(1.0)
    assert row[4] == pytest.approx(0.025)
    assert row[5] == pytest.approx(0.02)
    assert row[6] == pytest.approx(1.0)


@pytest.mark.usefixtures("learned")
def test_a_corrected_price_replaces_the_scores(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    day = DAYS[HORIZON + 1]
    store_predictions(db, example_rows(day))
    write_target(tmp_path, example_target(day))
    scoring.score_store(tmp_path, db)
    before = scored(db)[0][4]

    write_target(tmp_path, example_target(day, ccc=0.08))
    scoring.score_store(tmp_path, db)

    row = scored(db)[0]
    assert len(scored(db)) == 1
    assert row[4] == pytest.approx((0.03 + 0.02 + 0.06) / 3)
    assert row[4] != before
    assert row[5] == pytest.approx((0.01 + 0.03 + 0.08) / 3)
    assert outcomes(db)[2] == ("CCC", day.date(), 0.08)


def test_a_version_that_saw_the_answer_is_left_out(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Answer of DAYS[2] ends on DAYS[7]; DAYS[6] is one session too early, DAYS[7] is the boundary
    monkeypatch.setattr("stock_prediction.registry.learned_until", lambda version: DAYS[2])
    early, boundary = DAYS[6], DAYS[7]
    store_predictions(db, example_rows(early) + example_rows(boundary))
    write_target(tmp_path, example_target(early) + example_target(boundary))

    scoring.score_store(tmp_path, db)

    assert f"{early.date()}: version 3 may have seen the answer" in caplog.text
    assert f"{boundary.date()}: version 3" not in caplog.text
    assert [row[0] for row in scored(db)] == [boundary.date()]
    assert {row[1] for row in outcomes(db)} == {boundary.date()}


@pytest.mark.usefixtures("learned")
def test_two_versions_on_different_sessions(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []

    def learned_until(version: int) -> pd.Timestamp:
        seen.append(version)
        return TRAIN_END

    monkeypatch.setattr("stock_prediction.registry.learned_until", learned_until)
    first, second = DAYS[HORIZON + 1], DAYS[HORIZON + 2]
    store_predictions(db, example_rows(first, 1) + example_rows(second, 2))
    write_target(tmp_path, example_target(first) + example_target(second))

    scoring.score_store(tmp_path, db)

    assert seen == [1, 2]
    assert [(row[0], row[1], row[2]) for row in scored(db)] == [
        (first.date(), 1, 3),
        (second.date(), 2, 3),
    ]


@pytest.mark.usefixtures("learned")
def test_equal_predictions_give_rank_ic_zero(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    day = DAYS[HORIZON + 1]
    session = day.date()
    store_predictions(
        db,
        [("AAA", session, 0.01, 3), ("BBB", session, 0.01, 3), ("CCC", session, 0.01, 3)],
    )
    write_target(tmp_path, example_target(day))

    scoring.score_store(tmp_path, db)

    assert scored(db)[0][3] == pytest.approx(0.0)


@pytest.mark.usefixtures("learned")
def test_no_answer_yet_empties_the_tables(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    day = DAYS[HORIZON + 1]
    store_predictions(db, example_rows(day))
    write_target(tmp_path, example_target(day))
    scoring.score_store(tmp_path, db)
    later = DAYS[-1].date()
    store_predictions(db, example_rows(DAYS[-1]))
    target = pd.read_parquet(tmp_path / "target.parquet")
    target[target["date"] < DAYS[-1]].to_parquet(tmp_path / "target.parquet")

    scoring.score_store(tmp_path, db)

    assert f"no answer is known yet; the oldest prediction is of {later}" in caplog.text
    assert scored(db) == []
    assert outcomes(db) == []


def test_no_predictions(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    scoring.score_store(tmp_path, db)

    assert "no predictions yet" in caplog.text
    assert scored(db) == []
    assert outcomes(db) == []


@pytest.mark.usefixtures("learned")
def test_a_nan_rank_ic_is_stored_as_null(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    day = DAYS[HORIZON + 1]
    store_predictions(db, example_rows(day))
    write_target(tmp_path, [("AAA", day, 0.02), ("BBB", day, 0.02), ("CCC", day, 0.02)])

    scoring.score_store(tmp_path, db)

    assert scored(db)[0][3] is None


def test_everyone_may_read_the_scores_and_nobody_may_change_them(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    db.execute(online._TABLES)
    scoring.score_store(tmp_path, db)

    may = "SELECT has_table_privilege('public', %s, %s)"
    for table in ("predictions", "outcomes", "scores"):
        assert db.execute(may, (table, "SELECT")).fetchone() == (True,)
        assert db.execute(may, (table, "INSERT, UPDATE, DELETE, TRUNCATE")).fetchone() == (False,)
    assert db.execute(may, ("features", "SELECT")).fetchone() == (False,)
