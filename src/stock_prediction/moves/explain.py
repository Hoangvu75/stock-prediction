"""The rules that every explanation of a price move obeys, whoever chooses the articles.

A language model can name an article that it was never given, or write a number that stands nowhere.
What can be checked without a model is checked here, so that no chooser has to be trusted.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal

from stock_prediction.data.sources import VN_TZ

MOST_REASONS = 2
CLOSE = time(15)
# News of the evening still tells why the session went as it did
LATEST = time(21)

UNKNOWN_SOURCE = "unknown source"
TOO_MANY_REASONS = "too many reasons"
UNSUPPORTED_NUMBER = "unsupported number"

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Article:
    url: str
    title: str
    summary: str
    published_at: datetime


@dataclass(frozen=True)
class Company:
    """`name` is what to call it: the first of `names`, or the symbol if the news uses no other."""

    symbol: str
    name: str
    names: tuple[str, ...]
    business: str


@dataclass(frozen=True)
class Question:
    """What a chooser may see, so it never holds the expected answer. Moves are in percent."""

    id: str
    company: Company
    session: date
    previous_session: date
    move: float
    median: float
    down: int
    of: int
    articles: tuple[Article, ...]


@dataclass(frozen=True)
class Reason:
    url: str
    sentence: str


@dataclass(frozen=True)
class Answer:
    """`corrections` has one short text for each thing that the rules had to change."""

    reasons: tuple[Reason, ...] = ()
    corrections: tuple[str, ...] = ()


Chooser = Callable[[Question, Sequence[Article]], Sequence[Reason]]


def in_time(question: Question) -> tuple[Article, ...]:
    """The articles that can explain the session, oldest first.

    Earlier news was already in the price at the last close, and later news cannot be a cause.
    """
    after = datetime.combine(question.previous_session, CLOSE, VN_TZ)
    until = datetime.combine(question.session, LATEST, VN_TZ)
    kept = [article for article in question.articles if after < article.published_at <= until]
    return tuple(sorted(kept, key=lambda article: (article.published_at, article.url)))


def mentions(article: Article, company: Company) -> bool:
    """Whether the title or the summary has the symbol or a name of the company as whole words."""
    names = "|".join(re.escape(_composed(name)) for name in (company.symbol, *company.names))
    whole = re.compile(rf"(?<!\w)(?:{names})(?!\w)")
    return any(whole.search(_composed(text)) for text in (article.title, article.summary))


def explain(question: Question, choose: Chooser) -> Answer:
    """Ask for the reasons, then drop or repair whatever breaks a rule."""
    articles = in_time(question)
    if not articles:
        return Answer()
    given = {article.url: article for article in articles}
    chosen = choose(question, articles)
    known = [reason for reason in chosen if reason.url in given]
    corrections = [UNKNOWN_SOURCE] * (len(chosen) - len(known))
    # A dict keeps the place of the first, so going backwards makes the first reason win
    first = {reason.url: reason for reason in reversed(known)}
    unique = [first[url] for url in dict.fromkeys(reason.url for reason in known)]
    if len(unique) > MOST_REASONS:
        corrections.append(TOO_MANY_REASONS)
    reasons: list[Reason] = []
    for reason in unique[:MOST_REASONS]:
        article = given[reason.url]
        supported = _numbers(reason.sentence) <= _supported(question, article)
        if not supported:
            corrections.append(UNSUPPORTED_NUMBER)
        if not supported or not reason.sentence.strip():
            reason = replace(reason, sentence=article.title)
        reasons.append(reason)
    return Answer(tuple(reasons), tuple(corrections))


def _composed(text: str) -> str:
    """One form for a letter with its accents, which can also be written as separate characters."""
    return unicodedata.normalize("NFC", text)


def _supported(question: Question, article: Article) -> set[str]:
    """The numbers that a sentence about this article may use."""
    published = article.published_at.astimezone(VN_TZ).date()
    whole = [question.down, question.of]
    for day in (question.session, published):
        whole += [day.day, day.month, day.year]
    return (
        _numbers(article.title)
        | _numbers(article.summary)
        | _rounded(question.move)
        | _rounded(question.median)
        | {str(number) for number in whole}
    )


def _rounded(percent: float) -> set[str]:
    """Without a sign, because a sentence says "fell 6.2%"."""
    size = abs(Decimal(str(percent)))
    return {
        _one_form(str(size.quantize(Decimal(step), ROUND_HALF_UP))) for step in ("1", "0.1", "0.01")
    }


def _numbers(text: str) -> set[str]:
    return {_one_form(number) for number in _NUMBER.findall(text)}


def _one_form(number: str) -> str:
    """The same text for every way to write a number: 8.400, 8,400 and 8400, or 28,5 and 28.50.

    Vietnamese and English use the point and the comma the other way round, so only the count of
    digits after a separator tells what it means: exactly three are thousands, except after a 0.
    """
    whole, *groups = re.split("[.,]", number)
    if not whole.startswith("0"):
        while groups and len(groups[0]) == 3:
            whole += groups.pop(0)
    if len(groups) > 1:
        # Such as 28.12.2026, which has no single value
        return ".".join([whole, *groups])
    whole = whole.lstrip("0") or "0"
    fraction = groups[0].rstrip("0") if groups else ""
    return f"{whole}.{fraction}" if fraction else whole
