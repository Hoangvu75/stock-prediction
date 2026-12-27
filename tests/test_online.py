import logging
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
import pytest
from psycopg import sql

from stock_prediction import online


@contextmanager
def another_role(db: psycopg.Connection[tuple[object, ...]]) -> Iterator[None]:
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
        yield
    finally:
        db.execute("RESET ROLE")
        db.execute(
            sql.SQL("REVOKE USAGE ON SCHEMA {} FROM {}").format(
                sql.Identifier(schema[0]), sql.Identifier(role)
            )
        )
        db.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def write_session(
    root: Path,
    day: str,
    symbols: list[str],
    *,
    predictions: bool = True,
    prediction: float = 0.01,
    version: int = 3,
    feature_columns: dict[str, list[float]] | None = None,
    prediction_dates: list[str] | None = None,
    feature_symbols: list[str] | None = None,
) -> None:
    folder = root / day
    folder.mkdir(parents=True, exist_ok=True)
    feature_symbols = feature_symbols if feature_symbols is not None else symbols
    columns = feature_columns or {
        "ret_1": [0.1] * len(feature_symbols),
        "rsi_14": [50.0] * len(feature_symbols),
    }
    features = pd.DataFrame(
        {
            "symbol": feature_symbols,
            "date": pd.Timestamp(day),
            **columns,
        }
    )
    # An earlier day, so a reader that forgets the filter would store the wrong row
    earlier = features.assign(date=pd.Timestamp(day) - pd.Timedelta(days=1))
    if "ret_1" in earlier.columns:
        earlier = earlier.assign(ret_1=-1.0)
    pd.concat([earlier, features], ignore_index=True).to_parquet(folder / "features.parquet")
    if predictions:
        dates = prediction_dates or [day] * len(symbols)
        pd.DataFrame(
            {
                "date": pd.to_datetime(dates),
                "symbol": symbols,
                "prediction": prediction,
                "model_version": version,
            }
        ).to_parquet(folder / "predictions.parquet")


def stored(db: psycopg.Connection[tuple[object, ...]], table: str) -> list[tuple[object, ...]]:
    query = sql.SQL("SELECT * FROM {} ORDER BY session, symbol").format(sql.Identifier(table))
    return list(db.execute(query))


def bits(value: float) -> bytes:
    return struct.pack("!d", value)


def test_loads_every_missing_session_oldest_first(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_session(tmp_path, "2026-12-24", ["AAA", "BBB"], version=1)
    write_session(tmp_path, "2026-12-25", ["AAA"], version=2)
    (tmp_path / "2026-12-26").mkdir()
    write_session(tmp_path, "2026-12-26", ["AAA"], predictions=False)

    loaded = online.materialize(str(tmp_path), db, None)

    assert loaded == [date(2026, 12, 24), date(2026, 12, 25)]
    assert [row[1] for row in stored(db, "predictions")] == [
        date(2026, 12, 24),
        date(2026, 12, 24),
        date(2026, 12, 25),
    ]
    assert "2026-12-24: 2 symbols, version 1" in caplog.text
    assert "2026-12-25: 1 symbols, version 2" in caplog.text


def test_second_run_loads_nothing(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, None)

    assert online.materialize(str(tmp_path), db, None) == []
    assert "nothing to materialize" in caplog.text
    assert len(stored(db, "predictions")) == 1


def test_session_replaces_rows_including_a_symbol_that_left(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA", "BBB"], prediction=0.01, version=1)
    online.materialize(str(tmp_path), db, None)
    write_session(tmp_path, "2026-12-25", ["AAA"], prediction=0.05, version=2)

    loaded = online.materialize(str(tmp_path), db, date(2026, 12, 25))

    assert loaded == [date(2026, 12, 25)]
    predictions = stored(db, "predictions")
    assert [(row[0], row[2], row[3]) for row in predictions] == [("AAA", 0.05, 2)]
    assert [row[0] for row in stored(db, "features")] == ["AAA"]


def test_folder_without_predictions_is_ignored(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"], predictions=False)
    nested = tmp_path / "2026-12-24" / "archive"
    nested.mkdir(parents=True)
    pd.DataFrame({"symbol": ["AAA"]}).to_parquet(nested / "predictions.parquet")
    named = tmp_path / "latest"
    named.mkdir()
    pd.DataFrame({"symbol": ["AAA"]}).to_parquet(named / "predictions.parquet")

    assert online.materialize(str(tmp_path), db, None) == []
    assert stored(db, "predictions") == []


def test_asked_session_is_stored_before_a_broken_older_one(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-24", ["AAA", "AAA"])
    write_session(tmp_path, "2026-12-25", ["BBB"], prediction=0.03, version=5)

    with pytest.raises(online.MaterializeError, match="2026-12-24"):
        online.materialize(str(tmp_path), db, date(2026, 12, 25))

    predictions = stored(db, "predictions")
    features = stored(db, "features")
    assert [(row[0], row[1]) for row in predictions] == [("BBB", date(2026, 12, 25))]
    assert [(row[0], row[1]) for row in features] == [("BBB", date(2026, 12, 25))]


def test_a_file_that_is_not_parquet_names_the_reason(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    path = tmp_path / "2026-12-25" / "predictions.parquet"
    path.write_bytes(b"not parquet")

    with pytest.raises(online.MaterializeError, match="cannot read") as error:
        online.materialize(str(tmp_path), db, None)

    message = str(error.value)
    assert message.startswith(f"2026-12-25: cannot read {path.resolve()}: ")
    assert message != f"2026-12-25: cannot read {path.resolve()}: "


def test_session_the_source_does_not_have_is_an_error(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"], predictions=False)

    with pytest.raises(online.MaterializeError, match="2026-12-24"):
        online.materialize(str(tmp_path), db, date(2026, 12, 24))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"feature_symbols": ["AAA"]}, "no features for BBB"),
        ({"symbols": ["AAA", "AAA"]}, "duplicate symbols AAA"),
        ({"prediction_dates": ["2026-12-25", "2026-12-24"]}, "prediction date differs for BBB"),
        ({"prediction": float("nan")}, "non-finite values for AAA, BBB"),
        ({"prediction": float("inf")}, "non-finite values for AAA, BBB"),
    ],
)
def test_a_bad_session_is_refused_and_keeps_the_old_rows(
    db: psycopg.Connection[tuple[object, ...]],
    tmp_path: Path,
    kwargs: dict[str, object],
    match: str,
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA", "BBB"], prediction=0.02, version=4)
    online.materialize(str(tmp_path), db, None)
    before_predictions = stored(db, "predictions")
    before_features = stored(db, "features")
    changed = dict(kwargs)
    symbols = changed.pop("symbols", ["AAA", "BBB"])
    assert isinstance(symbols, list)
    write_session(tmp_path, "2026-12-25", symbols, **changed)  # type: ignore[arg-type]

    with pytest.raises(online.MaterializeError, match=match) as error:
        online.materialize(str(tmp_path), db, date(2026, 12, 25))

    assert "2026-12-25" in str(error.value)
    assert stored(db, "predictions") == before_predictions
    assert stored(db, "features") == before_features


def test_non_finite_feature_is_refused(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"], prediction=0.02)
    online.materialize(str(tmp_path), db, None)
    before = stored(db, "features")
    write_session(
        tmp_path,
        "2026-12-25",
        ["AAA"],
        feature_columns={"ret_1": [float("nan")], "rsi_14": [50.0]},
    )

    with pytest.raises(online.MaterializeError, match="non-finite values for AAA"):
        online.materialize(str(tmp_path), db, date(2026, 12, 25))

    assert stored(db, "features") == before


def test_floats_survive_jsonb_bit_for_bit(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    values = [0.1 + 0.2, 1e-17, -0.14090909090909087]
    write_session(
        tmp_path,
        "2026-12-25",
        ["AAA"],
        prediction=values[0],
        feature_columns={"odd": [values[1]], "rsi_14": [values[2]]},
    )

    online.materialize(str(tmp_path), db, None)

    features = db.execute("SELECT features FROM features WHERE symbol = 'AAA'").fetchone()
    prediction = db.execute("SELECT prediction FROM predictions WHERE symbol = 'AAA'").fetchone()
    assert features is not None and prediction is not None
    stored_features = features[0]
    assert isinstance(stored_features, dict)
    assert bits(float(stored_features["odd"])) == bits(values[1])
    assert bits(float(stored_features["rsi_14"])) == bits(values[2])
    assert isinstance(prediction[0], float)
    assert bits(prediction[0]) == bits(values[0])


def test_features_keep_the_columns_of_that_file(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(
        tmp_path,
        "2026-12-25",
        ["AAA"],
        feature_columns={"alpha": [1.5], "beta": [-2.25]},
    )

    online.materialize(str(tmp_path), db, None)

    row = db.execute("SELECT features FROM features").fetchone()
    assert row is not None
    assert row[0] == {"alpha": 1.5, "beta": -2.25}


def test_s3_filesystem_gets_the_endpoint_and_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class FakeS3:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

        def get_file_info(self, path: object) -> object:
            raise FileNotFoundError(path)

    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://127.0.0.1:9000")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(online, "S3FileSystem", FakeS3)

    with pytest.raises(online.MaterializeError):
        online.materialize("s3://stock-prediction-daily", None, None)  # type: ignore[arg-type]

    assert seen["scheme"] == "http"
    assert seen["endpoint_override"] == "127.0.0.1:9000"
    assert seen["region"] == "auto"


def test_only_the_session_date_is_taken_from_the_feature_history(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])

    online.materialize(str(tmp_path), db, None)

    row = db.execute("SELECT features FROM features").fetchone()
    assert row is not None
    assert isinstance(row[0], dict)
    # The file also has the day before, with ret_1 = -1
    assert row[0]["ret_1"] == 0.1


def test_latest_features_takes_the_newest_session_and_only_predicted_symbols(
    tmp_path: Path,
) -> None:
    older = [0.1 + 0.2, -0.14090909090909087]
    newer = [1e-17, 0.30000000000000004]
    write_session(
        tmp_path,
        "2026-12-24",
        ["AAA", "BBB"],
        feature_columns={"odd": older, "rsi_14": [50.0, 51.0]},
    )
    write_session(
        tmp_path,
        "2026-12-25",
        ["AAA"],
        feature_symbols=["AAA", "CCC"],
        feature_columns={"odd": newer, "rsi_14": [40.0, 41.0]},
    )

    day, frame = online.latest_features(str(tmp_path))

    assert day == date(2026, 12, 25)
    assert list(frame.columns) == ["symbol", "date", "odd", "rsi_14"]
    assert list(frame["symbol"]) == ["AAA"]
    assert bits(float(frame["odd"].iloc[0])) == bits(newer[0])
    assert bits(float(frame["rsi_14"].iloc[0])) == bits(40.0)
    # The file also has the day before; only the session itself is kept
    assert frame["date"].iloc[0] == pd.Timestamp("2026-12-25")


def test_latest_features_without_a_session_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(online.MaterializeError, match="no session"):
        online.latest_features(str(tmp_path))


def test_latest_features_refuses_a_predicted_symbol_without_features(tmp_path: Path) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA", "BBB"], feature_symbols=["AAA"])

    with pytest.raises(online.MaterializeError, match="no features for BBB"):
        online.latest_features(str(tmp_path))


def test_latest_features_refuses_a_session_without_symbols(tmp_path: Path) -> None:
    write_session(tmp_path, "2026-12-25", [])

    with pytest.raises(online.MaterializeError, match="no symbols"):
        online.latest_features(str(tmp_path))


def stored_sessions(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return list(db.execute("SELECT session, next_session FROM sessions ORDER BY session"))


def test_next_session_is_stored_with_the_asked_session_and_updated(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-24", ["AAA"])
    write_session(tmp_path, "2026-12-25", ["AAA"])

    online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 28))

    assert stored_sessions(db) == [(date(2026, 12, 25), date(2026, 12, 28))]
    assert {row[1] for row in stored(db, "predictions")} == {date(2026, 12, 24), date(2026, 12, 25)}

    online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 29))

    assert stored_sessions(db) == [(date(2026, 12, 25), date(2026, 12, 29))]


def test_without_next_session_an_existing_row_stays(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 28))

    online.materialize(str(tmp_path), db, date(2026, 12, 25))

    assert stored_sessions(db) == [(date(2026, 12, 25), date(2026, 12, 28))]


def test_next_session_that_is_not_later_writes_nothing(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])

    with pytest.raises(online.MaterializeError, match="2026-12-25"):
        online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 25))
    with pytest.raises(online.MaterializeError, match="2026-12-24"):
        online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 24))

    assert db.execute("SELECT to_regclass('features')").fetchone() == (None,)
    assert db.execute("SELECT to_regclass('predictions')").fetchone() == (None,)
    assert db.execute("SELECT to_regclass('sessions')").fetchone() == (None,)


def test_a_failed_sessions_insert_rolls_back_the_features(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    db.execute(
        """
        CREATE TABLE sessions (
            session date PRIMARY KEY,
            next_session date NOT NULL CHECK (false)
        )
        """
    )

    with pytest.raises(psycopg.Error):
        online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 28))

    assert stored(db, "features") == []
    assert stored(db, "predictions") == []
    assert stored_sessions(db) == []


def test_features_without_a_prediction_are_refused(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, None)
    before = stored(db, "features")

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute(
            """
            INSERT INTO features (symbol, session, features)
            VALUES ('AAA', '2026-12-26', '{}'::jsonb)
            """
        )
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute(
            """
            INSERT INTO features (symbol, session, features)
            VALUES ('BBB', '2026-12-25', '{}'::jsonb)
            """
        )
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute("DELETE FROM predictions")

    assert stored(db, "features") == before
    assert len(before) == 1


def test_a_store_from_before_the_key_gets_it_again(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, None)
    db.execute("ALTER TABLE features DROP CONSTRAINT features_have_predictions")

    online.materialize(str(tmp_path), db, date(2026, 12, 25))

    keys = db.execute(
        """
        SELECT count(*) FROM pg_constraint
        WHERE conname = 'features_have_predictions'
          AND conrelid = 'features'::regclass
        """
    ).fetchone()
    assert keys == (1,)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute(
            """
            INSERT INTO features (symbol, session, features)
            VALUES ('AAA', '2026-12-26', '{}'::jsonb)
            """
        )


def test_another_role_can_select_the_sessions_table(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, date(2026, 12, 25), date(2026, 12, 28))
    with another_role(db):
        rows = list(db.execute("SELECT session, next_session FROM sessions"))
        assert rows == [(date(2026, 12, 25), date(2026, 12, 28))]


def test_another_role_can_select_feature_sessions_but_not_values(
    db: psycopg.Connection[tuple[object, ...]], tmp_path: Path
) -> None:
    write_session(tmp_path, "2026-12-25", ["AAA"])
    online.materialize(str(tmp_path), db, None)
    with another_role(db):
        rows = list(db.execute("SELECT symbol, session FROM features"))
        assert rows == [("AAA", date(2026, 12, 25))]
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db.execute("SELECT features FROM features")
