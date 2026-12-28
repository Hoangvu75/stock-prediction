import json
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import mlflow
import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool, PoolTimeout

from stock_prediction import api, online
from stock_prediction.features import FEATURES
from stock_prediction.target import HORIZON
from tests.conftest import DAYS, pass_gate, register_lightgbm, served
from tests.test_online import write_session

SESSION = date(2026, 12, 25)
MODEL = "vn30-return-5d"
SERVICE = "returns"


@pytest.fixture
def pool(db: psycopg.Connection[tuple[object, ...]]) -> Iterator[ConnectionPool]:
    row = db.execute("SELECT current_schema()").fetchone()
    assert row is not None and isinstance(row[0], str)
    created = api.connection_pool(
        kwargs={"options": f"-c search_path={row[0]}", "application_name": row[0]}
    )
    yield created
    created.close()


def store(
    db: psycopg.Connection[tuple[object, ...]],
    root: Path,
    day: str,
    symbols: list[str],
    **options: Any,
) -> None:
    write_session(root, day, symbols, **options)
    online.materialize(str(root), db, None)


def logged(db: psycopg.Connection[tuple[object, ...]]) -> list[tuple[object, ...]]:
    try:
        return list(
            db.execute(
                "SELECT symbol, session, prediction, model_version FROM prediction_log ORDER BY id"
            )
        )
    except psycopg.errors.UndefinedTable:
        return []


def answering(
    prediction: float = 0.047, version: int = 5
) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"predictions": [prediction], "model_version": version})

    return httpx.Client(transport=httpx.MockTransport(handle), base_url="http://model"), seen


def client_for(pool: ConnectionPool, model: httpx.Client, name: str = MODEL) -> TestClient:
    return TestClient(api.create_app(pool, model, name))


def sent(request: httpx.Request) -> dict[str, Any]:
    instances = json.loads(request.content)["instances"]
    assert isinstance(instances, list) and len(instances) == 1
    features = instances[0]
    assert isinstance(features, dict)
    return features


# What the pool raises while PostgreSQL restarts: no connection in time, or one that breaks
TIMEOUT = PoolTimeout("couldn't get a connection after 2.00 sec")
AWAY = [TIMEOUT, psycopg.OperationalError("server closed the connection unexpectedly")]


@contextmanager
def database_away(pool: ConnectionPool, error: Exception = TIMEOUT) -> Iterator[list[str]]:
    """Every connection asked of the pool fails until the block ends; the list counts them."""
    asked: list[str] = []

    def refuse(*_args: object, **_kwargs: object) -> Any:
        asked.append("connection")
        raise error

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pool, "connection", refuse)
        yield asked


@pytest.mark.usefixtures("code_state")
def test_end_to_end_matches_the_model_on_the_same_row(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    data: pd.DataFrame,
    tmp_path: Path,
) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    directory = tmp_path / "model"
    model = served(version, directory, SERVICE)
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

    row = latest[latest["symbol"] == "AAA"]
    loaded = mlflow.pyfunc.load_model(str(directory))
    expected = float(
        np.asarray(loaded.predict(row[list(FEATURES)]), dtype="float64").reshape(-1)[0]
    )
    with client_for(pool, model, SERVICE) as client:
        assert client.get("/docs").status_code == 200
        response = client.get("/predictions/AAA")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "symbol": "AAA",
        "session": day.isoformat(),
        "prediction": expected,
        "horizon": HORIZON,
        "model_version": version,
    }
    assert logged(db) == [("AAA", day, expected, version)]


def test_lower_case_is_the_same_symbol_and_other_characters_are_refused(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering()
    with client_for(pool, model) as client:
        lower = client.get("/predictions/bsr")
        upper = client.get("/predictions/BSR")
        refused = client.get("/predictions/BS-R")

    assert lower.status_code == 200
    assert upper.status_code == 200
    assert lower.json() == upper.json()
    assert lower.json()["symbol"] == "BSR"
    assert refused.status_code == 422


def test_a_symbol_that_left_the_index_is_not_answered_from_old_features(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-24", ["AAA", "BBB"])
    store(db, tmp_path, "2026-12-25", ["AAA"])
    model, seen = answering()
    with client_for(pool, model) as client:
        response = client.get("/predictions/BBB")

    assert response.status_code == 404
    assert "BBB" in response.json()["detail"]
    assert "2026-12-25" in response.json()["detail"]
    assert seen == []
    assert logged(db) == []


def test_no_session_yet_is_unavailable(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    online.materialize(str(tmp_path), db, None)
    model, seen = answering()
    with client_for(pool, model) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == 503
    assert response.json()["detail"] == "no features yet"
    assert seen == []
    assert logged(db) == []


def test_missing_features_table_is_unavailable(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    model, seen = answering()
    with client_for(pool, model) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == 503
    assert response.json()["detail"] == "the database does not answer"
    assert "does not answer" in caplog.text
    assert seen == []
    assert logged(db) == []


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


def _status(code: int, text: str) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(code, text=text)

    return handle


def _json(body: object) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(body, allow_nan=True),
            headers={"content-type": "application/json"},
        )

    return handle


@pytest.mark.parametrize(
    ("handler", "status", "detail"),
    [
        (_timeout, 503, "the model server does not answer"),
        (_refused, 503, "the model server does not answer"),
        (_status(500, "boom"), 503, "the model server does not answer"),
        (_status(422, '{"detail": "bad"}'), 502, "the model server refused the features"),
        (
            _json({"predictions": [float("nan")], "model_version": 5}),
            502,
            "the model server gave an unusable answer",
        ),
        (
            _json({"predictions": [0.1, 0.2], "model_version": 5}),
            502,
            "the model server gave an unusable answer",
        ),
        (_json({"predictions": [0.1]}), 502, "the model server gave an unusable answer"),
    ],
)
def test_a_bad_model_answer_is_not_logged(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    status: int,
    detail: str,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://model")
    with client_for(pool, model) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == status
    assert response.json()["detail"] == detail
    assert logged(db) == []


@pytest.mark.parametrize(
    ("codes", "status", "calls"),
    [([503, 200], 200, 2), ([503, 503, 200], 503, 2), ([500, 200], 503, 1)],
)
def test_only_an_unreachable_pod_is_asked_again_and_only_once(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    codes: list[int],
    status: int,
    calls: int,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    seen: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        code = codes[len(seen) - 1]
        return httpx.Response(code, json={"predictions": [0.01], "model_version": 5})

    model = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://model")
    with client_for(pool, model) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == status
    assert len(seen) == calls
    assert len(set(seen)) == 1
    assert len(logged(db)) == (1 if status == 200 else 0)


def test_a_failed_insert_still_answers_and_logs_the_row(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering(prediction=0.047, version=5)
    with client_for(pool, model) as client:
        db.execute("DROP TABLE prediction_log")
        response = client.get("/predictions/BSR")

    assert response.status_code == 200
    assert response.json()["prediction"] == 0.047
    assert "BSR" in caplog.text
    assert "2026-12-25" in caplog.text
    assert "0.047" in caplog.text
    assert "5" in caplog.text
    assert logged(db) == []


def test_after_the_database_ends_the_connections_the_log_is_created_again(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering(prediction=0.02, version=4)
    with client_for(pool, model) as client:
        first = client.get("/predictions/BSR")
        assert first.status_code == 200
        db.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE application_name = current_schema()
            """
        )
        db.execute("DROP TABLE prediction_log")
        again = client.get("/predictions/BSR")

    assert again.status_code == 200
    assert logged(db) == [("BSR", SESSION, 0.02, 4)]


def test_the_version_comes_from_the_same_response_as_the_prediction(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    calls = {"n": 0}

    def handle(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200, json={"predictions": [0.01 * calls["n"]], "model_version": calls["n"]}
        )

    model = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://model")
    with client_for(pool, model) as client:
        first = client.get("/predictions/BSR")
        second = client.get("/predictions/BSR")

    assert first.json()["model_version"] == 1
    assert first.json()["prediction"] == 0.01
    assert second.json()["model_version"] == 2
    assert second.json()["prediction"] == 0.02
    assert logged(db) == [("BSR", SESSION, 0.01, 1), ("BSR", SESSION, 0.02, 2)]


def test_the_owner_may_read_the_log_and_public_may_not(
    db: psycopg.Connection[tuple[object, ...]],
) -> None:
    api._prepare(db)
    owner = db.execute(
        "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = current_database()"
    ).fetchone()
    assert owner is not None and isinstance(owner[0], str)
    relacl = db.execute(
        """
        SELECT relacl FROM pg_class
        WHERE relname = 'prediction_log'
          AND relnamespace = (SELECT oid FROM pg_namespace WHERE nspname = current_schema())
        """
    ).fetchone()
    nspacl = db.execute(
        "SELECT nspacl FROM pg_namespace WHERE nspname = current_schema()"
    ).fetchone()
    assert relacl is not None and nspacl is not None
    table_acl, schema_acl = relacl[0], nspacl[0]
    assert table_acl is None or isinstance(table_acl, list)
    assert schema_acl is None or isinstance(schema_acl, list)
    table = [] if table_acl is None else [str(item) for item in table_acl]
    namespace = [] if schema_acl is None else [str(item) for item in schema_acl]
    table_owner = [item for item in table if item.startswith(f"{owner[0]}=")]
    schema_owner = [item for item in namespace if item.startswith(f"{owner[0]}=")]
    assert table_owner and "r" in table_owner[0].split("=")[1].split("/")[0]
    assert schema_owner and "U" in schema_owner[0].split("=")[1].split("/")[0]
    assert not any(item.startswith("=") for item in table)
    assert not any(item.startswith("=") for item in namespace)


def test_healthz_answers_when_the_pool_cannot_connect(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, seen = answering()
    with client_for(pool, model) as client:
        pool.close()
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert seen == []


def _count(metrics: Any, status: str) -> float | None:
    value = metrics.get_sample_value("api_requests_total", {"status": status})
    return None if value is None else float(value)


def test_prediction_calls_are_counted_by_status(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-24", ["AAA", "BBB"])
    store(db, tmp_path, "2026-12-25", ["AAA"])
    model, _ = answering()
    app = api.create_app(pool, model, MODEL)
    with TestClient(app) as client:
        ok = client.get("/predictions/AAA")
        missing = client.get("/predictions/BBB")
        refused = client.get("/predictions/BS-R")
        health = client.get("/healthz")
        unknown = client.get("/no-such-path")
        docs = client.get("/docs")
        metrics_path = client.get("/metrics")

    assert ok.status_code == 200
    assert missing.status_code == 404
    assert refused.status_code == 422
    assert health.status_code == 200
    assert unknown.status_code == 404
    assert docs.status_code == 200
    assert metrics_path.status_code == 404
    metrics = app.state.metrics
    assert _count(metrics, "200") == 1
    assert _count(metrics, "404") == 1
    assert _count(metrics, "422") == 1
    assert _count(metrics, "500") == 0
    assert _count(metrics, "502") == 0
    assert _count(metrics, "503") == 0
    assert metrics.get_sample_value("api_request_seconds_count") == 3


@pytest.mark.parametrize(
    ("handler", "status"),
    [
        (_status(422, '{"detail": "bad"}'), "502"),
        (_timeout, "503"),
    ],
)
def test_a_bad_model_answer_is_counted(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    status: str,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://model")
    app = api.create_app(pool, model, MODEL)
    with TestClient(app) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == int(status)
    assert _count(app.state.metrics, status) == 1
    assert app.state.metrics.get_sample_value("api_request_seconds_count") == 1


def test_zero_status_series_exist_before_the_first_call(
    pool: ConnectionPool,
) -> None:
    model, _ = answering()
    metrics = api.create_app(pool, model, MODEL).state.metrics

    for status in ("200", "404", "422", "500", "502", "503"):
        assert _count(metrics, status) == 0


def test_an_unhandled_exception_counts_as_500(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering()

    def boom(*_args: object, **_kwargs: object) -> tuple[float, int]:
        raise RuntimeError("broken")

    monkeypatch.setattr(api, "_ask", boom)
    app = api.create_app(pool, model, MODEL)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == 500
    assert _count(app.state.metrics, "500") == 1
    assert _count(app.state.metrics, "200") == 0
    assert app.state.metrics.get_sample_value("api_request_seconds_count") == 1


def _without_database(metrics: Any) -> float | None:
    value = metrics.get_sample_value("api_answers_without_database_total")
    return None if value is None else float(value)


@pytest.mark.parametrize("error", AWAY, ids=["pool-timeout", "connection-lost"])
def test_while_the_database_is_away_every_symbol_of_the_held_session_answers(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    store(db, tmp_path, "2026-12-24", ["AAA", "BBB", "CCC"])
    columns = {"ret_1": [0.1, 0.2], "rsi_14": [50.0, 60.0]}
    store(db, tmp_path, "2026-12-25", ["AAA", "BBB"], feature_columns=columns)
    model, seen = answering()
    caplog.set_level(logging.WARNING)
    with client_for(pool, model) as client:
        assert client.get("/predictions/AAA").status_code == 200
        caplog.clear()
        with database_away(pool, error):
            first = client.get("/predictions/AAA")
            other = client.get("/predictions/BBB")
            left = client.get("/predictions/CCC")
            unknown = client.get("/predictions/ZZZ")

    assert first.status_code == 200
    assert first.json()["session"] == "2026-12-25"
    assert other.status_code == 200
    assert other.json()["symbol"] == "BBB"
    assert other.json()["session"] == "2026-12-25"
    assert [sent(request)["ret_1"] for request in seen] == [0.1, 0.1, 0.2]
    assert [sent(request)["rsi_14"] for request in seen] == [50.0, 50.0, 60.0]
    assert left.status_code == 404
    assert left.json()["detail"] == "CCC has no features for session 2026-12-25"
    assert unknown.status_code == 404
    assert unknown.json()["detail"] == "ZZZ has no features for session 2026-12-25"
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == api.__name__ and record.levelno == logging.WARNING
    ]
    # Only the first call asked the pool; the others answered from memory without trying
    assert len(warnings) == 1
    assert all("2026-12-25" in warning for warning in warnings)


def test_the_latest_session_is_held_from_startup(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, seen = answering()
    with client_for(pool, model) as client, database_away(pool):
        response = client.get("/predictions/BSR")

    assert response.status_code == 200
    assert response.json()["session"] == "2026-12-25"
    assert len(seen) == 1


def test_nothing_held_and_the_database_away_is_unavailable(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, seen = answering()
    app = api.create_app(pool, model, MODEL)
    # Away before startup: the session is in the database but was never held
    with database_away(pool), TestClient(app) as client:
        response = client.get("/predictions/BSR")

    assert response.status_code == 503
    assert response.json()["detail"] == "the database does not answer"
    assert "does not answer" in caplog.text
    assert seen == []
    assert _without_database(app.state.metrics) == 0


def test_answers_from_memory_are_counted(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["AAA"])
    model, _ = answering()
    app = api.create_app(pool, model, MODEL)
    metrics = app.state.metrics
    assert _without_database(metrics) == 0
    with TestClient(app) as client:
        assert client.get("/predictions/AAA").status_code == 200
        assert _without_database(metrics) == 0
        with database_away(pool):
            assert client.get("/predictions/AAA").status_code == 200
            assert client.get("/predictions/AAA").status_code == 200
            assert client.get("/predictions/ZZZ").status_code == 404

    assert _without_database(metrics) == 2
    assert _count(metrics, "200") == 3


def test_an_answer_from_memory_is_logged_for_later_and_no_insert_is_tried(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.ERROR)
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering(prediction=0.047, version=5)
    now = [0.0]
    monkeypatch.setattr(api, "monotonic", lambda: now[0])
    with client_for(pool, model) as client:
        with database_away(pool) as asked:
            response = client.get("/predictions/BSR")
        now[0] += api._RETRY_AFTER
        assert client.get("/predictions/BSR").status_code == 200

    assert response.status_code == 200
    assert response.json()["prediction"] == 0.047
    assert asked == ["connection"]
    line = "could not record symbol=BSR session=2026-12-25 prediction=0.047 model_version=5"
    assert line in caplog.text
    assert logged(db) == [("BSR", SESSION, 0.047, 5)]


def test_a_new_session_is_used_at_once_and_held_for_the_next_failure(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(db, tmp_path, "2026-12-24", ["AAA", "BBB"])
    model, seen = answering()
    now = [0.0]
    monkeypatch.setattr(api, "monotonic", lambda: now[0])
    with client_for(pool, model) as client:
        with database_away(pool):
            before = client.get("/predictions/BBB")
        columns = {"ret_1": [0.3, 0.4], "rsi_14": [50.0, 50.0]}
        store(db, tmp_path, "2026-12-25", ["AAA", "BBB"], feature_columns=columns)
        now[0] += api._RETRY_AFTER
        back = client.get("/predictions/AAA")
        with database_away(pool):
            after = client.get("/predictions/BBB")

    assert before.json()["session"] == "2026-12-24"
    assert back.json()["session"] == "2026-12-25"
    assert after.status_code == 200
    assert after.json()["session"] == "2026-12-25"
    assert [sent(request)["ret_1"] for request in seen] == [0.1, 0.3, 0.4]
    assert logged(db) == [("AAA", SESSION, 0.047, 5)]


def test_a_changed_feature_in_the_same_session_is_held(
    db: psycopg.Connection[tuple[object, ...]], pool: ConnectionPool, tmp_path: Path
) -> None:
    store(db, tmp_path, "2026-12-25", ["AAA", "BBB"])
    model, seen = answering()
    with client_for(pool, model) as client:
        columns = {"ret_1": [0.5, 0.1], "rsi_14": [50.0, 50.0]}
        write_session(tmp_path, "2026-12-25", ["AAA", "BBB"], feature_columns=columns)
        # Given the session: without it, one already stored is skipped
        online.materialize(str(tmp_path), db, SESSION)
        changed = client.get("/predictions/AAA")
        with database_away(pool):
            held = client.get("/predictions/AAA")

    assert changed.status_code == 200
    assert held.status_code == 200
    assert held.json()["session"] == "2026-12-25"
    assert [sent(request)["ret_1"] for request in seen] == [0.5, 0.5]


def test_after_the_database_does_not_answer_later_calls_skip_the_pool(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering()
    caplog.set_level(logging.WARNING)
    app = api.create_app(pool, model, MODEL)
    with TestClient(app) as client:
        assert client.get("/predictions/BSR").status_code == 200
        caplog.clear()
        with database_away(pool) as asked:
            first = client.get("/predictions/BSR")
            second = client.get("/predictions/BSR")
            third = client.get("/predictions/BSR")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 200
    assert asked == ["connection"]
    assert _without_database(app.state.metrics) == 3
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == api.__name__ and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "using session 2026-12-25 held in memory" in warnings[0]


def test_while_the_database_is_away_one_call_asks_again_every_five_seconds(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering()
    now = [0.0]
    monkeypatch.setattr(api, "monotonic", lambda: now[0])
    with client_for(pool, model) as client:
        assert client.get("/predictions/BSR").status_code == 200
        with database_away(pool) as asked:
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection"]
            now[0] = 4.9
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection"]
            now[0] = 5.0
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection", "connection"]
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection", "connection"]
            now[0] = 9.9
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection", "connection"]
            now[0] = 10.0
            assert client.get("/predictions/BSR").status_code == 200
            assert asked == ["connection", "connection", "connection"]


def test_while_one_call_waits_in_the_pool_another_answers_from_memory(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering()
    now = [0.0]
    monkeypatch.setattr(api, "monotonic", lambda: now[0])
    started = threading.Event()
    release = threading.Event()
    asked: list[str] = []

    def wait_then_fail(*_args: object, **_kwargs: object) -> Any:
        asked.append("connection")
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("the waiting call was not released")
        raise TIMEOUT

    with client_for(pool, model) as client:
        assert client.get("/predictions/BSR").status_code == 200
        with database_away(pool):
            assert client.get("/predictions/BSR").status_code == 200
        now[0] = api._RETRY_AFTER
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pool, "connection", wait_then_fail)
            retrying: list[Any] = []

            def retry() -> None:
                retrying.append(client.get("/predictions/BSR"))

            thread = threading.Thread(target=retry)
            thread.start()
            try:
                assert started.wait(timeout=5)
                other = client.get("/predictions/BSR")
                assert asked == ["connection"]
                assert other.status_code == 200
            finally:
                release.set()
                thread.join(timeout=5)
            assert not thread.is_alive()
            assert retrying[0].status_code == 200
            assert asked == ["connection"]


def test_after_five_seconds_the_database_is_used_again_and_recorded(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, _ = answering(prediction=0.047, version=5)
    now = [0.0]
    monkeypatch.setattr(api, "monotonic", lambda: now[0])
    with client_for(pool, model) as client:
        assert client.get("/predictions/BSR").status_code == 200
        with database_away(pool):
            assert client.get("/predictions/BSR").status_code == 200
        now[0] = api._RETRY_AFTER
        first = client.get("/predictions/BSR")
        second = client.get("/predictions/BSR")

    assert first.status_code == 200
    assert second.status_code == 200
    assert logged(db) == [
        ("BSR", SESSION, 0.047, 5),
        ("BSR", SESSION, 0.047, 5),
        ("BSR", SESSION, 0.047, 5),
    ]


def test_nothing_held_every_call_asks_the_pool(
    db: psycopg.Connection[tuple[object, ...]],
    pool: ConnectionPool,
    tmp_path: Path,
) -> None:
    store(db, tmp_path, "2026-12-25", ["BSR"])
    model, seen = answering()
    app = api.create_app(pool, model, MODEL)
    with database_away(pool) as asked, TestClient(app) as client:
        first = client.get("/predictions/BSR")
        second = client.get("/predictions/BSR")
        third = client.get("/predictions/BSR")

    assert first.status_code == 503
    assert second.status_code == 503
    assert third.status_code == 503
    assert first.json()["detail"] == "the database does not answer"
    # Startup load is one ask; then every prediction asks again
    assert len(asked) == 4
    assert seen == []
    assert _without_database(app.state.metrics) == 0
