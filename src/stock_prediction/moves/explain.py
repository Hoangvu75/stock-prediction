"""The rules that every explanation of a price move obeys, whoever chooses the articles.

A language model can name an article that it was never given, or write a sentence that sounds right
and is wrong. So a reason is a quote, which code can check completely, and no chooser is trusted.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time

from stock_prediction.data.sources import VN_TZ

MOST_REASONS = 2
CLOSE = time(15)
# News of the evening still tells why the session went as it did
LATEST = time(21)

UNKNOWN_SOURCE = "unknown source"
TOO_MANY_REASONS = "too many reasons"
CHANGED_WORDS = "changed the words"

# Not inside a word. A number such as 2.100 or 5,8 is one word, or "a profit of 2" would be a quote
_EDGE = r"(?!(?<=\w)\w|(?<=\d)[.,]\d|(?<=\d[.,])\d)"
# What a model adds or leaves out around a quote without changing it
_AROUND = " .…\"“”'\u2018\u2019"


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
    """`quote` is copied from the article."""

    url: str
    quote: str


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
        words = _comparable(reason.quote)
        if words and not _stands_in(words, article):
            corrections.append(CHANGED_WORDS)
            words = ""
        reasons.append(reason if words else replace(reason, quote=article.title))
    return Answer(tuple(reasons), tuple(corrections))


def _composed(text: str) -> str:
    """One form for a letter with its accents, which can also be written as separate characters."""
    return unicodedata.normalize("NFC", text)


def _comparable(text: str) -> str:
    """The words of a text, without what may differ in a copy: case, spaces and what is around."""
    return " ".join(_composed(text).casefold().split()).strip(_AROUND)


def _stands_in(words: str, article: Article) -> bool:
    """Whether the article has these words. A quote can run from the title into the summary."""
    whole = re.compile(_EDGE + re.escape(words) + _EDGE)
    joined = (f"{article.title}{between}{article.summary}" for between in (". ", " "))
    return any(whole.search(_comparable(text)) for text in joined)
