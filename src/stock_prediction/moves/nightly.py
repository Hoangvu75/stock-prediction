"""Explain the large moves of a session and store the answers in PostgreSQL.

Run it in the evening, after the prices and the news are stored. It can run again: the answers of a
session are replaced as a whole.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from psycopg import Connection

from stock_prediction.data.news import _site
from stock_prediction.moves.explain import Answer, Question, in_time
from stock_prediction.moves.model import LanguageModel
from stock_prediction.moves.questions import QuestionError, _session, load_companies
from stock_prediction.moves.trace import Tracer
from stock_prediction.moves.why import (
    PRICES,
    _moves,
    _question,
    _sessions,
    _stored,
    has_evening_news,
)
from stock_prediction.online import LOCK, open_source, read_table
from stock_prediction.universe import Universe

logger = logging.getLogger(__name__)

# In percent, with one decimal like the stored move. A smaller move is mostly the noise of a day.
WORTH_ASKING = 2.0

# Place 0 is the stock itself, 1 and 2 are its reasons
_TABLES = """
CREATE TABLE IF NOT EXISTS explanations (
    session date,
    symbol text,
    place integer,
    move double precision NOT NULL,
    median double precision NOT NULL,
    down integer NOT NULL,
    of_members integer NOT NULL,
    articles_read integer NOT NULL,
    quote text,
    title text,
    url text,
    site text,
    published_at timestamptz,
    corrections integer NOT NULL,
    model text NOT NULL,
    experiment_id text,
    trace_id text,
    answered_at timestamptz NOT NULL,
    PRIMARY KEY (session, symbol, place),
    -- A link to a trace needs both
    CHECK ((experiment_id IS NULL) = (trace_id IS NULL))
);
GRANT SELECT ON explanations TO PUBLIC;
"""


class StaleNews(QuestionError):
    """The news ends before the evening, so "no news explains it" could be wrong."""


@dataclass(frozen=True)
class Explanation:
    """`experiment_id` and `trace_id` are both set or both None."""

    question: Question
    answer: Answer
    model: str
    experiment_id: str | None
    trace_id: str | None
    answered_at: datetime


def load_questions(
    day: date, source: str, news: str, companies_path: Path, universe_path: Path
) -> list[Question]:
    """One question for each member of the index that moved enough, the largest move first."""
    companies = load_companies(companies_path)
    universe = Universe.load(universe_path)
    filesystem, root = open_source(source)
    path = f"{root}/{day}/prices.parquet"
    prices = read_table(filesystem, path, day)
    if missing := [name for name in PRICES if name not in prices.columns]:
        raise QuestionError(f"{path}: missing {', '.join(missing)}")
    moves = _moves(prices, _sessions(prices), day, path)
    if not moves.get(day):
        raise QuestionError(f"{path}: there is no move on {day}")
    sessions = {symbol: _session(moves, universe, day, symbol, path) for symbol in moves[day]}
    # The same for every stock
    previous = next(iter(sessions.values())).previous
    articles = _stored(news, previous, day)
    if not has_evening_news(articles, day):
        raise StaleNews(
            f"{news} has no article between 15:00 and 21:00 of {day}: "
            f"run `uv run stock-prediction save-news --to {news}`"
        )
    members = universe.members(day)
    asked = [
        symbol
        for symbol, session in sessions.items()
        if symbol in members and abs(session.move) >= WORTH_ASKING
    ]
    if unknown := sorted(set(asked) - set(companies)):
        raise QuestionError(f"{companies_path}: unknown symbol {', '.join(unknown)}")
    asked.sort(key=lambda symbol: (-abs(sessions[symbol].move), symbol))
    return [_question(companies[symbol], day, sessions[symbol], articles) for symbol in asked]


def ask(questions: Sequence[Question], choose: LanguageModel, tracer: Tracer) -> list[Explanation]:
    """All answers. One question that fails fails them all, but the traces are kept."""
    found: list[Explanation] = []
    try:
        for question in questions:
            answer, trace_id = tracer.explain(question, choose)
            now = datetime.now(UTC)
            found.append(
                Explanation(question, answer, choose.name, tracer.experiment_id, trace_id, now)
            )
    finally:
        arrived = tracer.finish()
    return [
        one if one.trace_id in arrived else replace(one, experiment_id=None, trace_id=None)
        for one in found
    ]


def store(connection: Connection[Any], day: date, explanations: Sequence[Explanation]) -> None:
    """Replace the answers of the session. The connection must be in autocommit mode."""
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        connection.execute(_TABLES)
        connection.execute("DELETE FROM explanations WHERE session = %s", (day,))
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO explanations
                    (session, symbol, place, move, median, down, of_members, articles_read,
                     quote, title, url, site, published_at,
                     corrections, model, experiment_id, trace_id, answered_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [row for explanation in explanations for row in _rows(explanation)],
            )
    logger.info(
        "%s: asked about %d stocks, %d with a reason, %d corrections",
        day,
        len(explanations),
        sum(bool(explanation.answer.reasons) for explanation in explanations),
        sum(len(explanation.answer.corrections) for explanation in explanations),
    )


def _rows(explanation: Explanation) -> list[tuple[Any, ...]]:
    question, answer = explanation.question, explanation.answer
    articles = {article.url: article for article in in_time(question)}
    texts: list[tuple[Any, ...]] = [(None,) * 5]
    for reason in answer.reasons:
        source = articles[reason.url]
        texts.append(
            (reason.quote, source.title, source.url, _site(source.url), source.published_at)
        )
    return [
        (
            question.session,
            question.company.symbol,
            place,
            question.move,
            question.median,
            question.down,
            question.of,
            len(articles),
            *of_place,
            len(answer.corrections),
            explanation.model,
            explanation.experiment_id,
            explanation.trace_id,
            explanation.answered_at,
        )
        for place, of_place in enumerate(texts)
    ]
