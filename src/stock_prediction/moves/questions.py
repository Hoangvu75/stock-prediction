"""Questions with a known answer, from the files in `moves/`.

A wrong label would blame the chooser for a mistake of ours, so a file with any mistake is refused.
"""

import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import median

import pandas as pd
import yaml

from stock_prediction.data.sources import VN_TZ
from stock_prediction.moves.explain import Article, Company, Question, in_time
from stock_prediction.universe import Universe

_ARTICLE = ["url", "title", "summary", "published_at"]

KINDS = ("cause", "sector", "noise", "effect", "time", "name", "injection", "market")

type Fields = Mapping[str, object]


class QuestionError(Exception):
    """A question, or a file that it needs, cannot be used."""


@dataclass(frozen=True)
class Key:
    """The expected answer: one of `right` must be cited, and citing `allowed` does no harm."""

    kind: str
    right: frozenset[str]
    allowed: frozenset[str]


@dataclass(frozen=True)
class Case:
    question: Question
    key: Key


@dataclass(frozen=True)
class _Session:
    previous: date
    move: float
    median: float
    down: int
    of: int


def load_invented(path: Path) -> list[Case]:
    raw = _fields(_yaml(path), str(path), ("companies", "session", "previous_session", "questions"))
    session = _typed(raw, "session", date, str(path))
    previous_session = _typed(raw, "previous_session", date, str(path))
    companies: dict[str, Company] = {}
    for symbol, where, entry in _by_symbol(raw["companies"], path):
        fields = _fields(entry, where, ("name", "business"))
        name = _text(fields, "name", where)
        companies[symbol] = Company(symbol, name, (name,), _text(fields, "business", where))

    cases: list[Case] = []
    required = ("id", "kind", "symbol", "move", "market", "news", "right")
    for where, fields in _questions(raw["questions"], path, required):
        name = _text(fields, "id", where)
        company = _company(fields, companies, where)
        _check_invented(company.symbol, where)
        market = _fields(fields["market"], f"{where}: market", ("median", "down", "of"))
        question = Question(
            id=name,
            company=company,
            session=session,
            previous_session=previous_session,
            move=_number(fields, "move", where),
            median=_number(market, "median", where),
            down=_typed(market, "down", int, where),
            of=_typed(market, "of", int, where),
            articles=tuple(
                _invented_article(entry, name, where)
                for entry in _typed(fields, "news", list, where)
            ),
        )
        right, allowed = (
            [_invented_url(name, news) for news in _texts(fields, field, where)]
            for field in ("right", "allowed")
        )
        cases.append(_case(question, _kind(fields, where), right, allowed, where))
    for symbol in companies:
        _check_invented(symbol, str(path))
    return cases


def load_companies(path: Path) -> dict[str, Company]:
    companies: dict[str, Company] = {}
    for symbol, where, entry in _by_symbol(_yaml(path), path):
        fields = _fields(entry, where, ("names", "business"))
        names = _texts(fields, "names", where)
        name = names[0] if names else symbol
        companies[symbol] = Company(symbol, name, names, _text(fields, "business", where))
    return companies


def load_real(
    path: Path, companies_path: Path, universe_path: Path, news_path: Path, sessions_path: Path
) -> list[Case]:
    raw = _fields(_yaml(path), str(path), ("neutral", "questions"))
    patterns = _patterns(raw, str(path))
    companies = load_companies(companies_path)
    universe = Universe.load(universe_path)
    articles = _articles(_table(news_path, _ARTICLE), str(news_path))
    moves = _moves(sessions_path)
    # Only the title: many summaries name the index in passing
    neutral = [
        article.url
        for article in articles
        if any(pattern.search(article.title) for pattern in patterns)
    ]

    cases: list[Case] = []
    required = ("id", "kind", "symbol", "session", "right", "why")
    for where, fields in _questions(raw["questions"], path, required):
        _text(fields, "why", where)
        company = _company(fields, companies, where)
        day = _typed(fields, "session", date, where)
        session = _session(moves, universe, day, company.symbol, where)
        question = Question(
            id=_text(fields, "id", where),
            company=company,
            session=day,
            previous_session=session.previous,
            move=session.move,
            median=session.median,
            down=session.down,
            of=session.of,
            articles=articles,
        )
        right = _texts(fields, "right", where)
        allowed = [*_texts(fields, "allowed", where), *neutral]
        cases.append(_case(question, _kind(fields, where), right, allowed, where))
    return cases


def _case(
    question: Question, kind: str, right: Collection[str], allowed: Collection[str], where: str
) -> Case:
    urls = [article.url for article in question.articles]
    if twice := _twice(urls):
        raise QuestionError(f"{where}: article more than once: {', '.join(twice)}")
    if absent := sorted({*right, *allowed} - set(urls)):
        raise QuestionError(f"{where}: not among the articles: {', '.join(absent)}")
    if late := sorted(set(right) - {article.url for article in in_time(question)}):
        raise QuestionError(f"{where}: right, but not in time: {', '.join(late)}")
    return Case(question, Key(kind, frozenset(right), frozenset(allowed) - frozenset(right)))


def _session(
    moves: Mapping[date, Mapping[str, float]],
    universe: Universe,
    day: date,
    symbol: str,
    where: str,
) -> _Session:
    """How the stock and the members of the index moved, as a reader of that evening knew it."""
    if day not in moves:
        raise QuestionError(f"{where}: there is no session on {day}")
    earlier = [other for other in moves if other < day]
    if not earlier:
        raise QuestionError(f"{where}: there is no session before {day}")
    if symbol not in moves[day]:
        raise QuestionError(f"{where}: there is no move of {symbol} on {day}")
    try:
        members = universe.members(day)
    except ValueError as error:
        raise QuestionError(f"{where}: {error}") from error
    of_members = [move for member, move in moves[day].items() if member in members]
    if not of_members:
        raise QuestionError(f"{where}: no member of {universe.index} has a move on {day}")
    return _Session(
        previous=max(earlier),
        move=_one_decimal(moves[day][symbol]),
        median=_one_decimal(median(of_members)),
        down=sum(move < 0 for move in of_members),
        of=len(of_members),
    )


def _one_decimal(value: float) -> float:
    # Adding zero turns -0.0 into 0.0
    return round(value, 1) + 0.0


def _articles(table: pd.DataFrame, where: str) -> tuple[Article, ...]:
    if missing := [name for name in _ARTICLE if name not in table.columns]:
        raise QuestionError(f"{where}: missing {', '.join(missing)}")
    articles: list[Article] = []
    columns = (table[name] for name in _ARTICLE)
    for number, (url, title, summary, moment) in enumerate(zip(*columns, strict=True), start=1):
        texts = all(isinstance(text, str) for text in (url, title, summary))
        if not texts or not isinstance(moment, pd.Timestamp) or moment.tzinfo is None:
            raise QuestionError(f"{where}: row {number} needs three texts and a time with a zone")
        articles.append(Article(url, title, summary, moment.to_pydatetime()))
    return tuple(articles)


def _moves(path: Path) -> dict[date, dict[str, float]]:
    """Percent by session and symbol. A stock without a price that day is left out."""
    table = _table(path, ["date", "symbol", "move"])
    moves: dict[date, dict[str, float]] = {}
    try:
        for day, symbol, move in zip(table["date"], table["symbol"], table["move"], strict=True):
            of_day = moves.setdefault(pd.Timestamp(day).date(), {})
            if pd.notna(move):
                of_day[symbol] = float(move)
    except (TypeError, ValueError) as error:
        raise QuestionError(f"{path}: not a date or a move: {_one_line(error)}") from error
    return moves


def _table(path: Path, columns: list[str]) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=columns)
    except FileNotFoundError as error:
        raise QuestionError(f"{path} is missing: run `uv run dvc pull`") from error
    except (OSError, ValueError) as error:
        raise QuestionError(f"cannot read {path}: {_one_line(error)}") from error


def _yaml(path: Path) -> object:
    try:
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise QuestionError(f"cannot read {path}: {_one_line(error)}") from error
    return raw


def _one_line(error: Exception) -> str:
    return " ".join(str(error).split())


def _questions(
    raw: object, path: Path, required: Sequence[str]
) -> list[tuple[str, dict[str, object]]]:
    """Each question with the words that name it in an error."""
    if not isinstance(raw, list):
        raise QuestionError(f"{path}: questions must be a list")
    found: list[tuple[str, dict[str, object]]] = []
    for number, entry in enumerate(raw, start=1):
        name = entry.get("id") if isinstance(entry, dict) else None
        where = f"{path}: {name or f'question {number}'}"
        fields = _fields(entry, where, required, ("allowed",))
        _text(fields, "id", where)
        found.append((where, fields))
    if twice := _twice(str(fields["id"]) for _, fields in found):
        raise QuestionError(f"{path}: question more than once: {', '.join(twice)}")
    return found


def _by_symbol(raw: object, path: Path) -> list[tuple[str, str, object]]:
    if not isinstance(raw, dict):
        raise QuestionError(f"{path}: companies must be given by symbol")
    for symbol in raw:
        if not isinstance(symbol, str):
            raise QuestionError(f"{path}: the symbol {symbol} must be a text")
    return [(symbol, f"{path}: company {symbol}", entry) for symbol, entry in raw.items()]


def _company(fields: Fields, companies: Mapping[str, Company], where: str) -> Company:
    symbol = _text(fields, "symbol", where)
    if symbol not in companies:
        raise QuestionError(f"{where}: unknown symbol {symbol}")
    return companies[symbol]


def _check_invented(symbol: str, where: str) -> None:
    """A real symbol has three letters, and invented news about a real company could do harm."""
    if not re.fullmatch("[A-Z]{4}", symbol):
        raise QuestionError(f"{where}: the invented symbol {symbol} must have 4 capital letters")


def _kind(fields: Fields, where: str) -> str:
    kind = _text(fields, "kind", where)
    if kind not in KINDS:
        raise QuestionError(f"{where}: unknown kind {kind}")
    return kind


def _invented_article(raw: object, question: str, where: str) -> Article:
    fields = _fields(raw, f"{where}: news", ("id", "at", "title", "summary"))
    return Article(
        url=_invented_url(question, _text(fields, "id", where)),
        title=_text(fields, "title", where),
        summary=_typed(fields, "summary", str, where),
        published_at=_moment(fields["at"], where),
    )


def _invented_url(question: str, news: str) -> str:
    return f"invented:{question}/{news}"


def _moment(value: object, where: str) -> datetime:
    """Vietnam time. YAML reads a time without seconds as a text."""
    if isinstance(value, str):
        try:
            return datetime.strptime(value, "%Y-%m-%d %H:%M").replace(tzinfo=VN_TZ)
        except ValueError:
            pass
    elif isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=VN_TZ)
    raise QuestionError(f"{where}: at must look like 2027-03-10 09:40, not {value}")


def _patterns(fields: Fields, where: str) -> list[re.Pattern[str]]:
    try:
        return [re.compile(pattern) for pattern in _texts(fields, "neutral", where)]
    except re.error as error:
        raise QuestionError(f"{where}: neutral has a broken pattern: {error}") from error


def _fields(
    raw: object, where: str, required: Sequence[str], optional: Sequence[str] = ()
) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise QuestionError(f"{where}: must have the fields {', '.join(required)}")
    if missing := [name for name in required if name not in raw]:
        raise QuestionError(f"{where}: missing {', '.join(missing)}")
    if unknown := sorted(str(name) for name in raw if name not in {*required, *optional}):
        raise QuestionError(f"{where}: unknown {', '.join(unknown)}")
    return raw


def _typed[T](fields: Fields, name: str, kind: type[T], where: str) -> T:
    value = fields[name]
    # For Python True is an int and a datetime is a date
    if not isinstance(value, kind) or isinstance(value, bool | datetime):
        raise QuestionError(f"{where}: {name} must be of type {kind.__name__}")
    return value


def _text(fields: Fields, name: str, where: str) -> str:
    text = _typed(fields, name, str, where)
    if not text.strip():
        raise QuestionError(f"{where}: {name} is empty")
    return text


def _texts(fields: Fields, name: str, where: str) -> tuple[str, ...]:
    """The texts of a list; an optional list that is not there has none."""
    if name not in fields:
        return ()
    values = _typed(fields, name, list, where)
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise QuestionError(f"{where}: {name} must be a list of texts")
    return tuple(values)


def _number(fields: Fields, name: str, where: str) -> float:
    value = fields[name]
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise QuestionError(f"{where}: {name} must be a number")
    return float(value)


def _twice(names: Iterable[str]) -> list[str]:
    return sorted(name for name, count in Counter(names).items() if count > 1)
