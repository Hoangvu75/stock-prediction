import logging
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psycopg
import pyarrow.parquet  # type: ignore[import-untyped]
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from stock_prediction import answers, api, online, registry
from stock_prediction.features import FEATURES
from tests.conftest import DAYS, pass_gate, register_lightgbm, served
from tests.test_online import write_session

SESSION = date(2026, 12, 25)
SERVICE = "returns"


def schema_of(db: psycopg.Connection[tuple[object, ...]]) -> str:
    row = db.execute("SELECT current_schema()").fetchone()
    assert row is not None and isinstance(row[0], str)
    return row[0]


def prepare_log(db: psycopg.Connection[tuple[object, ...]]) -> str:
    db.execute(api._LOG)
    return schema_of(db)


def insert(
    db: psycopg.Connection[tuple[object, ...]],
    answered_at: datetime,
    symbol: str,
    session: date,
    prediction: float,
    version: int = 5,
) -> None:
    db.execute(
        """
        INSERT INTO prediction_log (answered_at, symbol, session, prediction, model_version)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (answered_at, symbol, session, prediction, version),
    )


def saved_rows(folder: Path, day: str) -> pd.DataFrame:
    return pd.read_parquet(folder / f"{day}.parquet")


def checks(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return list(
        db.execute(
            """
            SELECT symbol, session, model_version, answers, different,
                   lowest, highest, expected, first_different, last_different
            FROM answer_checks
            ORDER BY session, model_version, symbol
            """
        )
    )


def fake_predict(monkeypatch: pytest.MonkeyPatch, values: dict[str, float]) -> list[int]:
    seen: list[int] = []

    def predict(version: int, features: pd.DataFrame) -> pd.DataFrame:
        seen.append(version)
        rows = features[["date", "symbol"]].copy()
        rows["prediction"] = [values.get(str(symbol), float("nan")) for symbol in rows["symbol"]]
        rows = rows.dropna(subset=["prediction"])
        rows["model_version"] = version
        return rows

    monkeypatch.setattr(registry, "predict_with", predict)
    return seen


def test_missing_log_is_not_an_error(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = schema_of(db)

    answers.save(str(tmp_path / "out"), db, schema)
    answers.check(str(tmp_path), db, schema)

    assert caplog.text.count("the API has not answered yet") == 2
    assert not (tmp_path / "out").exists()
    assert db.execute("SELECT to_regclass('answer_checks')").fetchone() == (None,)


def test_save_writes_one_file_per_utc_day_and_ignores_other_names(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 25, 23, 0, tzinfo=UTC), "FPT", SESSION, 0.0043)
    insert(db, datetime(2026, 12, 26, 1, 0, tzinfo=UTC), "FPT", SESSION, 0.0257)
    folder = tmp_path / "answers"
    folder.mkdir()
    (folder / "notes.txt").write_text("ignore", encoding="utf-8")
    pd.DataFrame({"id": [1]}).to_parquet(folder / "latest.parquet")

    answers.save(str(folder), db, schema)

    first = saved_rows(folder, "2026-12-25")
    second = saved_rows(folder, "2026-12-26")
    assert list(first.columns) == [
        "id",
        "answered_at",
        "symbol",
        "session",
        "prediction",
        "model_version",
    ]
    assert list(first["id"]) == [1]
    assert list(first["prediction"]) == [0.0043]
    assert list(second["id"]) == [2]
    assert list(second["prediction"]) == [0.0257]
    assert "2026-12-25: 1 new answers, 1 in the file" in caplog.text
    assert "2026-12-26: 1 new answers, 1 in the file" in caplog.text
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "ignore"


def test_save_creates_a_missing_local_folder(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.01)
    folder = tmp_path / "missing" / "answers"

    answers.save(str(folder), db, schema)

    assert (folder / "2026-12-26.parquet").is_file()


def test_newest_day_is_saved_again_with_later_rows(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 26, 8, 0, tzinfo=UTC), "AAA", SESSION, 0.01)
    answers.save(str(tmp_path), db, schema)
    insert(db, datetime(2026, 12, 26, 18, 0, tzinfo=UTC), "BBB", SESSION, 0.02)

    answers.save(str(tmp_path), db, schema)

    rows = saved_rows(tmp_path, "2026-12-26")
    assert list(rows["symbol"]) == ["AAA", "BBB"]
    assert list(rows["id"]) == [1, 2]
    assert "2026-12-26: 1 new answers, 2 in the file" in caplog.text


def test_a_file_never_loses_a_row_when_the_database_is_created_again(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 26, 8, 0, tzinfo=UTC), "AAA", SESSION, 0.01)
    insert(db, datetime(2026, 12, 26, 9, 0, tzinfo=UTC), "BBB", SESSION, 0.02)
    answers.save(str(tmp_path), db, schema)
    db.execute("DROP TABLE prediction_log")
    db.execute(api._LOG)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "CCC", SESSION, 0.03)

    answers.save(str(tmp_path), db, schema)

    rows = saved_rows(tmp_path, "2026-12-26")
    assert list(rows["symbol"]) == ["AAA", "BBB", "CCC"]
    assert list(rows["id"]) == [1, 2, 1]
    assert list(rows["prediction"]) == [0.01, 0.02, 0.03]


def test_a_gap_of_several_days_is_written_oldest_first(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 24, 10, 0, tzinfo=UTC), "AAA", date(2026, 12, 23), 0.01)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.02)
    insert(db, datetime(2026, 12, 25, 10, 0, tzinfo=UTC), "AAA", date(2026, 12, 24), 0.03)

    answers.save(str(tmp_path), db, schema)

    written = [
        line.split(": ", 1)[0][-10:]
        for line in caplog.text.splitlines()
        if " new answers, " in line
    ]
    assert written == ["2026-12-24", "2026-12-25", "2026-12-26"]
    assert [path.name for path in sorted(tmp_path.glob("*.parquet"))] == [
        "2026-12-24.parquet",
        "2026-12-25.parquet",
        "2026-12-26.parquet",
    ]


def test_second_save_writes_nothing(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.01)
    answers.save(str(tmp_path), db, schema)
    path = tmp_path / "2026-12-26.parquet"
    before_mtime = path.stat().st_mtime_ns
    before_bytes = path.read_bytes()
    caplog.clear()

    answers.save(str(tmp_path), db, schema)

    assert path.stat().st_mtime_ns == before_mtime
    assert path.read_bytes() == before_bytes
    assert "no new answers" in caplog.text
    assert "new answers," not in caplog.text


def test_the_tolerance_keeps_a_tiny_gap_and_flags_a_larger_one(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-25", ["AAA", "BBB"])
    expected = 0.0043
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, expected + 1e-12)
    insert(db, datetime(2026, 12, 26, 10, 1, tzinfo=UTC), "BBB", SESSION, expected + 1e-6)
    fake_predict(monkeypatch, {"AAA": expected, "BBB": expected})

    answers.check(str(tmp_path), db, schema)

    rows = checks(db)
    assert [(row[0], row[4]) for row in rows] == [("AAA", 0), ("BBB", 1)]
    assert rows[0][8] is None
    assert rows[0][9] is None
    assert rows[1][8] == datetime(2026, 12, 26, 10, 1, tzinfo=UTC)
    assert rows[1][9] == datetime(2026, 12, 26, 10, 1, tzinfo=UTC)


def test_a_vietnam_answer_is_saved_on_the_utc_day_and_a_second_save_keeps_the_type(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    schema = prepare_log(db)
    vietnam = timezone(timedelta(hours=7))
    db.execute("SET TIME ZONE 'Asia/Ho_Chi_Minh'")
    insert(db, datetime(2026, 12, 26, 2, 0, tzinfo=vietnam), "AAA", SESSION, 0.01)
    folder = tmp_path / "answers"

    answers.save(str(folder), db, schema)

    path = folder / "2026-12-25.parquet"
    assert path.is_file()
    assert not (folder / "2026-12-26.parquet").exists()
    rows = saved_rows(folder, "2026-12-25")
    assert list(rows["id"]) == [1]
    schema_before = pyarrow.parquet.read_schema(path)

    db.execute("SET TIME ZONE 'UTC'")
    answers.save(str(folder), db, schema)

    assert pyarrow.parquet.read_schema(path) == schema_before
    again = saved_rows(folder, "2026-12-25")
    assert list(again["id"]) == [1]
    assert len(again) == 1


def test_check_compares_with_the_pipeline_and_a_second_run_loads_no_model(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-25", ["AAA", "FPT"])
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.0043)
    insert(db, datetime(2026, 12, 26, 11, 0, tzinfo=UTC), "FPT", SESSION, 0.0043)
    insert(db, datetime(2026, 12, 26, 11, 1, tzinfo=UTC), "FPT", SESSION, 0.0257)
    insert(db, datetime(2026, 12, 26, 11, 2, tzinfo=UTC), "FPT", SESSION, 0.0257)
    insert(db, datetime(2026, 12, 26, 11, 3, tzinfo=UTC), "FPT", SESSION, 0.0043)
    insert(db, datetime(2026, 12, 26, 11, 4, tzinfo=UTC), "FPT", SESSION, 0.0043)
    seen = fake_predict(monkeypatch, {"AAA": 0.0043, "FPT": 0.0043})

    answers.check(str(tmp_path), db, schema)

    assert seen == [5]
    rows = checks(db)
    assert [(row[0], row[3], row[4], row[5], row[6], row[7]) for row in rows] == [
        ("AAA", 1, 0, 0.0043, 0.0043, 0.0043),
        ("FPT", 5, 2, 0.0043, 0.0257, 0.0043),
    ]
    assert rows[0][8] is None
    assert rows[0][9] is None
    assert rows[1][8] == datetime(2026, 12, 26, 11, 1, tzinfo=UTC)
    assert rows[1][9] == datetime(2026, 12, 26, 11, 2, tzinfo=UTC)
    assert "2026-12-25  version 5  6 answers, 2 different" in caplog.text
    assert (
        "FPT 2026-12-25 version 5: 2 of 5 answers are different, +0.43% to +2.57% instead of +0.43%"
        in caplog.text
    )
    privilege = "SELECT has_table_privilege('public', 'answer_checks', 'SELECT')"
    assert db.execute(privilege).fetchone() == (True,)
    caplog.clear()
    seen.clear()

    def refuse(version: int, features: pd.DataFrame) -> pd.DataFrame:
        raise AssertionError(f"loaded version {version}")

    monkeypatch.setattr(registry, "predict_with", refuse)
    answers.check(str(tmp_path), db, schema)

    assert "no new answers" in caplog.text
    assert "version 5" not in caplog.text
    assert checks(db) == rows


def test_more_answers_later_check_the_pair_again(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-25", ["AAA"])
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.0043)
    fake_predict(monkeypatch, {"AAA": 0.0043})
    answers.check(str(tmp_path), db, schema)
    insert(db, datetime(2026, 12, 26, 11, 0, tzinfo=UTC), "AAA", SESSION, 0.0043)
    caplog.clear()

    answers.check(str(tmp_path), db, schema)

    assert checks(db)[0][3] == 2
    assert "2026-12-25  version 5  2 answers, all as the pipeline computes" in caplog.text


def test_a_symbol_without_an_expected_value(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-25", ["AAA"])
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "ZZZ", SESSION, 0.01)
    insert(db, datetime(2026, 12, 26, 11, 0, tzinfo=UTC), "ZZZ", SESSION, 0.01)
    fake_predict(monkeypatch, {"AAA": 0.0043})

    answers.check(str(tmp_path), db, schema)

    row = checks(db)[0]
    assert row[0] == "ZZZ"
    assert row[3] == 2
    assert row[4] == 2
    assert row[5] == 0.01
    assert row[6] == 0.01
    assert row[7] is None
    assert (
        "ZZZ 2026-12-25 version 5: 2 of 2 answers are different, +1.00% instead of nothing"
        in caplog.text
    )


def test_an_unreadable_session_does_not_stop_the_others(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-24", ["AAA"])
    write_session(tmp_path, "2026-12-25", ["AAA"])
    (tmp_path / "2026-12-24" / "predictions.parquet").write_bytes(b"not parquet")
    insert(db, datetime(2026, 12, 25, 10, 0, tzinfo=UTC), "AAA", date(2026, 12, 24), 0.0043)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.0043)
    fake_predict(monkeypatch, {"AAA": 0.0043})

    answers.check(str(tmp_path), db, schema)

    assert "2026-12-24: cannot read" in caplog.text
    assert [row[1] for row in checks(db)] == [SESSION]
    assert "2026-12-25  version 5  1 answers, all as the pipeline computes" in caplog.text
    assert "2026-12-24  version 5" not in caplog.text


def test_pairs_are_checked_oldest_session_first(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    schema = prepare_log(db)
    write_session(tmp_path, "2026-12-24", ["AAA"], version=1)
    write_session(tmp_path, "2026-12-25", ["AAA"], version=2)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.0043, 2)
    insert(db, datetime(2026, 12, 25, 10, 0, tzinfo=UTC), "AAA", date(2026, 12, 24), 0.0043, 1)
    fake_predict(monkeypatch, {"AAA": 0.0043})

    answers.check(str(tmp_path), db, schema)

    lines = [line for line in caplog.text.splitlines() if "answers," in line]
    assert "2026-12-24  version 1" in lines[0]
    assert "2026-12-25  version 2" in lines[1]


def test_a_wrong_source_raises(
    db: psycopg.Connection[tuple[object, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = prepare_log(db)
    insert(db, datetime(2026, 12, 26, 10, 0, tzinfo=UTC), "AAA", SESSION, 0.01)
    fake_predict(monkeypatch, {"AAA": 0.0043})

    with pytest.raises(online.MaterializeError, match="source must be s3:// or a folder"):
        answers.check("ftp://example", db, schema)


@pytest.mark.usefixtures("code_state")
def test_end_to_end_finds_the_answers_after_a_feature_changed(
    db: psycopg.Connection[tuple[object, ...]],
    data: pd.DataFrame,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version = register_lightgbm(data)
    pass_gate(version)
    day = DAYS[-1].date()
    latest = data[data["date"] == DAYS[-1]]
    folder = tmp_path / "store" / day.isoformat()
    folder.mkdir(parents=True)
    latest[["symbol", "date", *FEATURES]].to_parquet(folder / "features.parquet")
    pd.DataFrame(
        {
            "date": latest["date"],
            "symbol": latest["symbol"],
            "prediction": 0.0,
            "model_version": version,
        }
    ).to_parquet(folder / "predictions.parquet")
    online.materialize(str(tmp_path / "store"), db, None)
    schema = schema_of(db)
    pool = api.connection_pool(
        kwargs={"options": f"-c search_path={schema}", "application_name": schema}
    )
    directory = tmp_path / "model"
    model = served(version, directory, SERVICE)
    row = latest[latest["symbol"] == "AAA"]
    loaded = mlflow.pyfunc.load_model(str(directory))
    expected = float(
        np.asarray(loaded.predict(row[list(FEATURES)]), dtype="float64").reshape(-1)[0]
    )
    try:
        with TestClient(api.create_app(pool, model, SERVICE)) as client:
            first = client.get("/predictions/AAA")
            held = db.execute("SELECT features FROM features WHERE symbol = 'AAA'").fetchone()
            assert held is not None and isinstance(held[0], dict)
            changed = dict(held[0])
            changed["ret_5"] = float(changed["ret_5"]) + 1.0
            db.execute(
                "UPDATE features SET features = %s WHERE symbol = 'AAA'",
                (Jsonb(changed),),
            )
            second = client.get("/predictions/AAA")
    finally:
        pool.close()

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["prediction"] == expected
    assert second.json()["prediction"] != expected

    answers.check(str(tmp_path / "store"), db, schema)

    stored = checks(db)
    assert len(stored) == 1
    assert stored[0][0] == "AAA"
    assert stored[0][1] == day
    assert stored[0][2] == version
    assert stored[0][3] == 2
    assert stored[0][4] == 1
    first_prediction = first.json()["prediction"]
    second_prediction = second.json()["prediction"]
    assert stored[0][5] == min(first_prediction, second_prediction)
    assert stored[0][6] == max(first_prediction, second_prediction)
    assert stored[0][7] == expected
    logged = list(db.execute("SELECT answered_at FROM prediction_log ORDER BY id"))
    assert stored[0][8] == logged[1][0]
    assert stored[0][9] == logged[1][0]
    assert f"{day}  version {version}  2 answers, 1 different" in caplog.text
    assert f"AAA {day} version {version}: 1 of 2 answers are different" in caplog.text
