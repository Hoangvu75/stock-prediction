"""Answer a symbol from the latest features, the model server, and a log of each answer."""

import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import date
from time import perf_counter
from typing import Annotated, Any

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Path, Request, Response
from prometheus_client import CollectorRegistry, Counter, Histogram
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

from stock_prediction.target import HORIZON

logger = logging.getLogger(__name__)

# Own lock: materialize holds another one, and the two must not wait for each other
_LOCK = 0x53504149

_LOG = """
CREATE TABLE IF NOT EXISTS prediction_log (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    answered_at timestamptz NOT NULL DEFAULT now(),
    symbol text NOT NULL,
    session date NOT NULL,
    prediction double precision NOT NULL,
    model_version integer NOT NULL
)
"""

# The pipeline owns the database and is the only reader of the log
_GRANT = """
DO $$
DECLARE
    owner name;
BEGIN
    SELECT pg_catalog.pg_get_userbyid(datdba) INTO owner
    FROM pg_catalog.pg_database
    WHERE datname = current_database();
    EXECUTE format('GRANT USAGE ON SCHEMA %I TO %I', current_schema(), owner);
    EXECUTE format('GRANT SELECT ON %I.prediction_log TO %I', current_schema(), owner);
END
$$
"""

# Always one row: the latest session of any symbol, and this symbol's features if it has them
_LATEST = """
SELECT latest.session, held.features
FROM (SELECT max(session) AS session FROM features) AS latest
LEFT JOIN features AS held
    ON held.session = latest.session AND held.symbol = %s
"""

Symbol = Annotated[str, Path(pattern=r"^[A-Za-z0-9]{1,10}$")]
# The API waits on the database and the model; the long buckets catch a stall
_SECONDS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


class Prediction(BaseModel):
    symbol: str = Field(description="Stock symbol in upper case")
    session: date = Field(description="Session of the features used for this prediction")
    prediction: float = Field(description="Predicted return over the next horizon sessions")
    horizon: int = Field(description="Number of trading sessions the return covers")
    model_version: int = Field(description="Model version that produced the prediction")


def _prepare(connection: psycopg.Connection[Any]) -> None:
    # On every new connection, not at startup: the database may be deleted and created again
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
        connection.execute(_LOG)
        connection.execute(_GRANT)


def connection_pool(kwargs: Mapping[str, object] | None = None) -> ConnectionPool:
    """A pool that reads PG* variables and creates prediction_log on each new connection."""
    connect: dict[str, object] = {"autocommit": True}
    if kwargs:
        connect.update(kwargs)
    return ConnectionPool(
        "",
        kwargs=connect,
        min_size=1,
        max_size=5,
        open=False,
        timeout=2,
        check=ConnectionPool.check_connection,
        configure=_prepare,
    )


def create_app(pool: ConnectionPool, model: httpx.Client, model_name: str) -> FastAPI:
    """The pool and the client are given, so a test can bring its own."""
    # Own registry: two apps can live in one process, as in the tests
    metrics = CollectorRegistry()
    requests = Counter(
        "api_requests",
        "Calls for a prediction by HTTP status",
        ["status"],
        registry=metrics,
    )
    seconds = Histogram(
        "api_request_seconds",
        "Seconds to answer a call for a prediction",
        registry=metrics,
        buckets=_SECONDS,
    )
    # Prometheus cannot see the first increase of a series that is born with a value
    for status in ("200", "404", "422", "500", "502", "503"):
        requests.labels(status=status)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        pool.open()
        # Longer than this and Kubernetes should start the process again
        pool.wait(timeout=30)
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="VN30 predictions", lifespan=lifespan)
    app.state.metrics = metrics

    @app.middleware("http")
    async def counted(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not request.url.path.startswith("/predictions/"):
            return await call_next(request)
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            requests.labels(status="500").inc()
            seconds.observe(perf_counter() - started)
            raise
        requests.labels(status=str(response.status_code)).inc()
        seconds.observe(perf_counter() - started)
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/predictions/{symbol}")
    def predict(symbol: Symbol) -> Prediction:
        symbol = symbol.upper()
        session, features = _features(pool, symbol)
        prediction, version = _ask(model, model_name, features)
        _record(pool, symbol, session, prediction, version)
        return Prediction(
            symbol=symbol,
            session=session,
            prediction=prediction,
            horizon=HORIZON,
            model_version=version,
        )

    return app


def _features(pool: ConnectionPool, symbol: str) -> tuple[date, dict[str, Any]]:
    try:
        with pool.connection() as connection:
            row = connection.execute(_LATEST, (symbol,)).fetchone()
    except (psycopg.Error, PoolTimeout) as error:
        logger.error("the database does not answer: %s", error)
        raise HTTPException(status_code=503, detail="the database does not answer") from None
    if row is None or row[0] is None:
        raise HTTPException(status_code=503, detail="no features yet")
    session, features = row
    if not isinstance(session, date) or not isinstance(features, dict):
        raise HTTPException(
            status_code=404, detail=f"{symbol} has no features for session {session}"
        )
    return session, features


def _ask(model: httpx.Client, model_name: str, features: dict[str, Any]) -> tuple[float, int]:
    # The connection is already back in the pool: the model may take the whole timeout
    path, body = f"/v1/models/{model_name}:predict", {"instances": [features]}
    try:
        response = model.post(path, json=body)
        if response.status_code == 503:
            # The Gateway did not reach the pod. With a canary, it may choose the other version now
            logger.warning("asking the model server again: %s", response.text[:500])
            response = model.post(path, json=body)
    except httpx.RequestError as error:
        logger.error("the model server does not answer: %r", error)
        raise HTTPException(status_code=503, detail="the model server does not answer") from None
    if response.status_code >= 500:
        logger.error("the model server failed: %s %s", response.status_code, response.text[:500])
        raise HTTPException(status_code=503, detail="the model server does not answer")
    if response.status_code != 200:
        logger.error("the model server refused the features: %s", response.text[:500])
        raise HTTPException(status_code=502, detail="the model server refused the features")
    try:
        answer: object = response.json()
    except ValueError:
        answer = None
    parsed = usable(answer)
    if parsed is None:
        logger.error("the model server gave an unusable answer: %s", response.text[:500])
        raise HTTPException(status_code=502, detail="the model server gave an unusable answer")
    return parsed


def usable(body: object) -> tuple[float, int] | None:
    if not isinstance(body, dict):
        return None
    predictions = body.get("predictions")
    version = body.get("model_version")
    # From the same body: with a canary, two versions answer at the same time
    if not isinstance(predictions, list) or len(predictions) != 1:
        return None
    value = predictions[0]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if isinstance(version, bool) or not isinstance(version, int):
        return None
    return number, version


def _record(
    pool: ConnectionPool, symbol: str, session: date, prediction: float, version: int
) -> None:
    try:
        with pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO prediction_log (symbol, session, prediction, model_version)
                VALUES (%s, %s, %s, %s)
                """,
                (symbol, session, prediction, version),
            )
    except Exception as error:
        # The caller already has a right answer; the line is enough to insert the row later
        logger.error(
            "could not record symbol=%s session=%s prediction=%s model_version=%s: %s",
            symbol,
            session,
            prediction,
            version,
            error,
        )
