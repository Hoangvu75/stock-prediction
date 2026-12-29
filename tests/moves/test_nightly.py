import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import mlflow
import pandas as pd
import psycopg
import pytest
from mlflow.entities import Trace
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from stock_prediction.moves import command, nightly
from stock_prediction.moves.explain import Answer, Article, Question, Reason
from stock_prediction.moves.nightly import Explanation, StaleNews, load_questions
from stock_prediction.moves.questions import QuestionError
from stock_prediction.online import MaterializeError
from tests.moves import BEFORE, SESSION, article, at, question, write_table
from tests.moves.fake_ollama import FakeOllama, said, write_model_files
from tests.moves.test_command import failure, serve
from tests.moves.test_why import store as store_news

Db = psycopg.Connection[tuple[object, ...]]
Traces = Callable[[], list[Trace]]

MORNING = article(
    "https://www.alpha.test/customer", "Private customer", "AAA lost it", at(SESSION, 9)
)
EVENING = article("https://beta.test/bank", "Private bank", "All banks", at(SESSION, 16))


def write_prices(folder: Path, day: date = SESSION, **closes: float | None) -> None:
    """The prices of the source, 100 in the session before."""
    rows = [
        (symbol, pd.Timestamp(of_day), close, close, close, close, 1000)
        for symbol, last in closes.items()
        for of_day, close in ((day - timedelta(days=1), 100.0), (day, last))
    ]
    columns = ["symbol", "date", "open", "high", "low", "close", "volume"]
    write_table(folder / f"daily/{day}/prices.parquet", pd.DataFrame(rows, columns=columns))


@pytest.fixture
def source(repository: Path) -> Path:
    """AAA rose by 2.0%, BBB fell by 5.0%, CCC fell by 1.9%, and DDD is not a member any more."""
    write_model_files(repository)
    write_prices(repository, AAA=102.0, BBB=95.0, CCC=98.1, DDD=50.0)
    store_news(repository / "daily/news", SESSION, MORNING, EVENING)
    return repository


@pytest.fixture
def database(db: Db, monkeypatch: pytest.MonkeyPatch) -> Db:
    """The connections of the command use the schema of this test too."""
    [[schema]] = db.execute("SELECT current_schema()").fetchall()
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema}")
    return db


def load(folder: Path, day: date = SESSION) -> list[Question]:
    return load_questions(
        day,
        str(folder / "daily"),
        str(folder / "daily/news"),
        folder / "config/companies.yaml",
        folder / "config/universe.yaml",
    )


def asked(folder: Path) -> list[tuple[str, float]]:
    return [(one.company.symbol, one.move) for one in load(folder)]


def run(*arguments: str) -> None:
    command.main(["nightly", "--session", str(SESSION), "--source", "daily", *arguments])


def fail(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    fixed = ("nightly", "--session", str(SESSION), "--source", "daily")
    return failure(capsys, *fixed, *arguments)


def rows(db: Db, columns: str = "symbol, place") -> Sequence[tuple[object, ...]]:
    query = f"SELECT {columns} FROM explanations ORDER BY session, symbol, place"  # noqa: S608
    return db.execute(query.encode()).fetchall()


def explanation(symbol: str, *reasons: Reason) -> Explanation:
    about = question(MORNING, EVENING)
    about = replace(about, company=replace(about.company, symbol=symbol))
    return Explanation(
        about, Answer(reasons), "made-up:1b", None, None, datetime(2027, 3, 10, tzinfo=UTC)
    )


# Questions


def test_members_that_moved_enough_are_asked_about_largest_first(source: Path) -> None:
    questions = load(source)

    assert [one.id for one in questions] == ["BBB-2027-03-10", "AAA-2027-03-10"]
    first = questions[0]
    assert (first.session, first.previous_session) == (SESSION, BEFORE)
    assert (first.move, first.median, first.down, first.of) == (-5.0, -1.9, 2, 3)
    assert questions[1].company.names == ("Triple A", "3A")
    assert [one.articles for one in questions] == [(MORNING, EVENING)] * 2


@pytest.mark.parametrize(
    ("close", "is_asked"),
    [
        (102.0, True),
        (98.0, True),
        (101.9, False),
        (98.1, False),
        # The rule reads the move as it is stored and shown, with one decimal
        (101.96, True),
        (101.94, False),
        (100.0, False),
        (None, False),
    ],
)
def test_a_move_of_two_percent_is_enough(close: float | None, is_asked: bool, source: Path) -> None:
    write_prices(source, AAA=close, BBB=100.0, CCC=100.0)

    assert [symbol for symbol, _ in asked(source)] == (["AAA"] if is_asked else [])


def test_equal_moves_are_asked_about_by_symbol(source: Path) -> None:
    write_prices(source, CCC=103.0, AAA=97.0, BBB=103.0)

    assert asked(source) == [("AAA", -3.0), ("BBB", 3.0), ("CCC", 3.0)]


def test_prices_and_news_are_read_once(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    original = pd.read_parquet

    def reading(path: str, **options: object) -> pd.DataFrame:
        read.append(Path(path).name)
        return original(path, **options)  # type: ignore[call-overload, no-any-return]

    earlier = article("https://alpha.test/earlier", published_at=at(BEFORE, 16))
    store_news(source / "daily/news", BEFORE, earlier)
    monkeypatch.setattr(pd, "read_parquet", reading)

    assert len(load(source)) == 2
    assert read == ["prices.parquet", f"{BEFORE}.parquet", f"{SESSION}.parquet"]


@pytest.mark.parametrize(
    ("moment", "is_stale"),
    [
        (at(SESSION, 15), True),
        (at(SESSION, 15, 0, 1), False),
        (at(SESSION, 21), False),
        (at(SESSION, 21, 0, 1), True),
    ],
)
def test_news_that_ends_before_the_evening_is_refused(
    moment: datetime, is_stale: bool, source: Path
) -> None:
    store_news(source / "daily/news", SESSION, MORNING, replace(EVENING, published_at=moment))

    if is_stale:
        with pytest.raises(StaleNews, match="no article between 15:00 and 21:00 of 2027-03-10"):
            load(source)
    else:
        assert len(load(source)) == 2


def test_old_news_is_refused_even_without_a_large_move(source: Path) -> None:
    write_prices(source, AAA=100.0, BBB=100.0)
    store_news(source / "daily/news", SESSION, MORNING)

    with pytest.raises(StaleNews):
        load(source)


def test_a_source_that_cannot_be_used_is_refused(source: Path) -> None:
    path = source / f"daily/{SESSION}/prices.parquet"

    # The first day of the file has no session before it
    path.rename(path.with_name("old.parquet"))
    prices = pd.read_parquet(path.with_name("old.parquet"))
    write_table(path, prices[prices["date"] == pd.Timestamp(SESSION)])
    with pytest.raises(QuestionError, match="there is no move on 2027-03-10"):
        load(source)

    write_table(path, prices[prices["date"] == pd.Timestamp(BEFORE)])
    with pytest.raises(QuestionError, match="there is no move on 2027-03-10"):
        load(source)

    write_table(path, prices.drop(columns="close"))
    with pytest.raises(QuestionError, match="missing close"):
        load(source)

    path.unlink()
    with pytest.raises(MaterializeError, match="cannot read"):
        load(source)


def test_a_member_without_a_company_is_refused(source: Path) -> None:
    path = source / "config/companies.yaml"
    path.write_text("AAA: {names: [], business: bank}\n", encoding="utf-8")

    with pytest.raises(QuestionError, match=r"companies\.yaml: unknown symbol BBB"):
        load(source)


# The whole command


def test_every_answer_is_stored_with_its_trace(
    source: Path,
    database: Db,
    stored_traces: Traces,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level(logging.INFO)
    server = FakeOllama((1, "aaa LOST it"), (2, "Other words"))
    serve(server, monkeypatch)
    start = datetime.now(UTC)

    run()

    # The largest move first
    assert [prompt.split()[0] for prompt in server.prompts] == ["BBB", "AAA"]
    traces = {
        one.info.tags["symbol"]: (one.info.experiment_id, one.info.trace_id)
        for one in stored_traces()
    }
    assert len(traces) == 2
    assert set(rows(database, "symbol, experiment_id, trace_id")) == {
        (symbol, *trace) for symbol, trace in traces.items()
    }
    found = rows(database, "*")
    assert [row[:-1] for row in found if row[1] == "AAA"] == [
        (SESSION, "AAA", place, 2.0, -1.9, 2, 3, 2, *texts, 1, "made-up:1b", *traces["AAA"])
        for place, texts in enumerate(
            [
                (None, None, None, None, None),
                (
                    "aaa LOST it",
                    "Private customer",
                    MORNING.url,
                    "alpha.test",
                    MORNING.published_at,
                ),
                ("Private bank", "Private bank", EVENING.url, "beta.test", EVENING.published_at),
            ]
        )
    ]
    assert [row[1:4] for row in found[3:]] == [("BBB", place, -5.0) for place in range(3)]
    for row in found:
        assert isinstance(row[-1], datetime)
        assert start <= row[-1] <= datetime.now(UTC)
    ours = [one for one in caplog.records if one.name.startswith("stock_prediction")]
    assert [one.getMessage() for one in ours] == [
        "2027-03-10: asked about 2 stocks, 2 with a reason, 2 corrections"
    ]
    printed = "".join(capfd.readouterr()) + caplog.text
    for secret in ("rivate", "LOST", "alpha.test", "Other words"):
        assert secret not in printed


@pytest.mark.usefixtures("source", "mlflow_store")
def test_a_stock_without_a_reason_has_one_row(
    database: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(FakeOllama(), monkeypatch)

    run()

    columns = "symbol, place, quote, title, url, site, published_at, corrections"
    empty = (0, None, None, None, None, None, 0)
    assert rows(database, columns) == [("AAA", *empty), ("BBB", *empty)]


@pytest.mark.usefixtures("mlflow_store")
def test_old_news_asks_and_stores_nothing(
    source: Path, database: Db, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store_news(source / "daily/news", SESSION, MORNING)
    server = FakeOllama()
    serve(server, monkeypatch)

    out = fail(capsys)

    assert "daily/news has no article between 15:00 and 21:00 of 2027-03-10" in out
    assert server.requests == []
    assert database.execute("SELECT to_regclass('explanations')").fetchone() == (None,)


@pytest.mark.usefixtures("mlflow_store")
def test_the_news_can_be_elsewhere(
    source: Path, database: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    (source / "daily/news").rename(source / "other")
    serve(FakeOllama(), monkeypatch)

    run("--news", "other")

    assert rows(database) == [("AAA", 0), ("BBB", 0)]


@pytest.mark.usefixtures("mlflow_store")
def test_running_again_replaces_the_session(
    source: Path, database: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrected price can also take a stock out."""
    before = explanation("OLD")
    before = replace(before, question=replace(before.question, session=BEFORE))
    nightly.store(database, BEFORE, [before])
    server = FakeOllama((1, ""), (2, ""))
    serve(server, monkeypatch)
    run()
    first = [(SESSION, symbol, place) for symbol in ("AAA", "BBB") for place in range(3)]
    assert rows(database, "session, symbol, place") == [(BEFORE, "OLD", 0), *first]

    write_prices(source, AAA=103.0, BBB=100.0, CCC=100.0)
    server.reasons.pop()
    run()

    assert rows(database, "session, symbol, place, move") == [
        (BEFORE, "OLD", 0, -6.2),
        (SESSION, "AAA", 0, 3.0),
        (SESSION, "AAA", 1, 3.0),
    ]


def test_a_failure_of_the_model_stores_nothing_and_keeps_the_traces(
    source: Path,
    database: Db,
    stored_traces: Traces,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class FailsLater(FakeOllama):
        def handle(self, request: httpx.Request) -> httpx.Response:
            if len(self.prompts) == 1:
                self.broken["/api/chat"] = said("Private words")
            return super().handle(request)

    nightly.store(database, SESSION, [explanation("OLD")])
    server = FailsLater((1, ""))
    serve(server, monkeypatch)

    assert fail(capsys) == "/api/chat: the model did not write JSON\n"

    assert len(server.prompts) == 2
    assert rows(database) == [("OLD", 0)]
    assert [str(one.info.state) for one in stored_traces()] == ["OK", "ERROR"]


@pytest.mark.usefixtures("source", "mlflow_store")
def test_mlflow_that_is_away_leaves_the_trace_empty(
    database: Db, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    serve(FakeOllama((1, "")), monkeypatch)

    run()

    assert rows(database, "symbol, place, experiment_id, trace_id") == [
        (symbol, place, None, None) for symbol in ("AAA", "BBB") for place in (0, 1)
    ]
    assert "no traces" in caplog.text


@pytest.mark.usefixtures("source", "mlflow_store")
def test_only_the_trace_that_did_not_arrive_is_left_empty(
    database: Db, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    looked_up: list[str] = []

    def get_trace(_: object, trace_id: str, **__: object) -> None:
        looked_up.append(trace_id)
        if len(looked_up) == 1:
            raise mlflow.MlflowException("not there", error_code=RESOURCE_DOES_NOT_EXIST)

    monkeypatch.setattr(mlflow.MlflowClient, "get_trace", get_trace)
    serve(FakeOllama(), monkeypatch)

    run()

    experiment = mlflow.MlflowClient().get_experiment_by_name("explain-moves")
    assert experiment is not None
    # BBB was asked about first
    assert rows(database, "symbol, experiment_id, trace_id") == [
        ("AAA", experiment.experiment_id, looked_up[1]),
        ("BBB", None, None),
    ]
    assert "1 of 2 traces did not reach MLflow" in caplog.messages


@pytest.mark.usefixtures("mlflow_store")
def test_a_quiet_session_needs_no_model_and_removes_the_old_rows(
    source: Path, database: Db, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    nightly.store(database, SESSION, [explanation("OLD")])
    write_prices(source, AAA=100.0, BBB=101.0, CCC=99.0)
    server = FakeOllama()
    serve(server, monkeypatch)

    run()

    assert server.requests == []
    assert rows(database) == []
    assert "asked about 0 stocks, 0 with a reason, 0 corrections" in caplog.messages[-1]


@pytest.mark.usefixtures("source", "mlflow_store")
def test_a_database_that_is_away_is_one_line_before_any_question(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "9")
    server = FakeOllama()
    serve(server, monkeypatch)

    assert fail(capsys).startswith("PostgreSQL: connection failed")
    assert server.requests == []


# The table


def test_a_failure_in_the_middle_keeps_the_old_rows(db: Db) -> None:
    nightly.store(db, SESSION, [explanation("OLD", Reason(MORNING.url, "Quote"))])

    twice = [explanation("NEW"), explanation("NEW")]
    with pytest.raises(psycopg.errors.UniqueViolation):
        nightly.store(db, SESSION, twice)

    assert rows(db) == [("OLD", 0), ("OLD", 1)]


def test_everyone_may_read_the_explanations_and_nobody_may_change_them(db: Db) -> None:
    nightly.store(db, SESSION, [])

    may = "SELECT has_table_privilege('public', 'explanations', %s)"
    assert db.execute(may, ("SELECT",)).fetchone() == (True,)
    assert db.execute(may, ("INSERT, UPDATE, DELETE, TRUNCATE",)).fetchone() == (False,)


@pytest.mark.parametrize(("experiment_id", "trace_id"), [("7", None), (None, "tr-1")])
def test_half_of_a_link_to_a_trace_is_refused(
    experiment_id: str | None, trace_id: str | None, db: Db
) -> None:
    half = replace(explanation("AAA"), experiment_id=experiment_id, trace_id=trace_id)

    with pytest.raises(psycopg.errors.CheckViolation):
        nightly.store(db, SESSION, [half])


def test_the_place_of_an_article(db: Db) -> None:
    late: Article = replace(EVENING, url="https://alpha.test/late", published_at=at(SESSION, 22))
    about = explanation("AAA", Reason(EVENING.url, "Quote"))
    about = replace(about, experiment_id="7", trace_id="tr-1")
    about = replace(about, question=replace(about.question, articles=(late, EVENING)))

    nightly.store(db, SESSION, [about])

    # The late article was not read
    assert rows(db, "place, url, experiment_id, trace_id, articles_read") == [
        (0, None, "7", "tr-1", 1),
        (1, EVENING.url, "7", "tr-1", 1),
    ]
