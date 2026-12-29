"""Tell why a stock moved in one session, from stored news and real prices.

The question is built like the graded ones, so the score of the model says how far to trust it.
"""

import unicodedata
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from stock_prediction.data.calendar import trading_sessions
from stock_prediction.data.news import _held, _site
from stock_prediction.data.sources import VN_TZ
from stock_prediction.moves.explain import (
    CLOSE,
    LATEST,
    Answer,
    Article,
    Company,
    Question,
    in_time,
)
from stock_prediction.moves.questions import (
    QuestionError,
    _articles,
    _one_line,
    _Session,
    _session,
    _table,
    load_companies,
)
from stock_prediction.online import open_source
from stock_prediction.universe import Universe

NOTHING_FOUND = "Không tìm thấy tin nào giải thích được mức thay đổi này."
NO_PROOF = "Đây là tin có thể liên quan, không phải lý do được chứng minh."
NO_EVENING_NEWS = "Lưu ý: chưa có tin nào sau 15:00 của phiên này, nên câu trả lời có thể thiếu."

# The columns of the prices that a move needs
PRICES = ["date", "symbol", "close"]


def load_question(
    symbol: str,
    day: date | None,
    news: str,
    prices_path: Path,
    companies_path: Path,
    universe_path: Path,
) -> Question:
    """The question about the last session of the prices, unless `day` asks for another one."""
    companies = load_companies(companies_path)
    if symbol not in companies:
        raise QuestionError(f"{companies_path}: unknown symbol {symbol}")
    prices = _table(prices_path, PRICES)
    sessions = _sessions(prices)
    if not sessions:
        raise QuestionError(f"{prices_path}: there is no session")
    day = day or sessions[-1]
    moves = _moves(prices, sessions, day, str(prices_path))
    session = _session(moves, Universe.load(universe_path), day, symbol, str(prices_path))
    return _question(companies[symbol], day, session, _stored(news, session.previous, day))


def has_evening_news(articles: Iterable[Article], day: date) -> bool:
    """Whether news after the close is there. Without it, the news was read too early or is lost."""
    close, latest = (datetime.combine(day, moment, VN_TZ) for moment in (CLOSE, LATEST))
    return any(close < article.published_at <= latest for article in articles)


def describe(question: Question, answer: Answer) -> str:
    """The answer for a reader in Vietnam."""
    symbol = question.company.symbol
    lines = [
        f"{symbol} {_change(question.move)} trong phiên {question.session:%d/%m/%Y}. "
        f"VN30: trung vị {_change(question.median)}, "
        f"{question.down} trên {question.of} mã giảm.",
        "",
    ]
    articles = {article.url: article for article in in_time(question)}
    if answer.reasons:
        lines.append("Tin có thể là lý do:")
        for reason in answer.reasons:
            article = articles[reason.url]
            published_at = article.published_at.astimezone(VN_TZ)
            lines += [
                f'- "{_printable(reason.quote)}"',
                f"  {_printable(article.title)} ({_site(article.url)}, {published_at:%d/%m %H:%M})",
                f"  {_printable(article.url)}",
            ]
        lines += ["", NO_PROOF]
    else:
        lines.append(NOTHING_FOUND)
    lines.append(f"Đã đọc {len(articles)} tin.")
    return "\n".join(lines)


def _sessions(prices: pd.DataFrame) -> list[date]:
    return [stamp.date() for stamp in trading_sessions(prices)]


def _question(
    company: Company, day: date, session: _Session, articles: tuple[Article, ...]
) -> Question:
    return Question(
        id=f"{company.symbol}-{day}",
        company=company,
        session=day,
        previous_session=session.previous,
        move=session.move,
        median=session.median,
        down=session.down,
        of=session.of,
        articles=articles,
    )


def _moves(
    prices: pd.DataFrame, sessions: Sequence[date], day: date, where: str
) -> dict[date, dict[str, float]]:
    """Every session, but with the moves in percent only for the one that is asked about.

    A stock without a price in one of the two sessions has no move.
    """
    moves: dict[date, dict[str, float]] = {session: {} for session in sessions}
    earlier = [session for session in sessions if session < day]
    if day in moves and earlier:
        before, after = pd.Timestamp(earlier[-1]), pd.Timestamp(day)
        of_both = prices[prices["date"].isin([before, after]) & (prices["close"] > 0)]
        try:
            closes = of_both.pivot(index="symbol", columns="date", values="close")
        except ValueError as error:
            raise QuestionError(f"{where}: {_one_line(error)}") from error
        closes = closes.reindex(columns=[before, after])
        percent = ((closes[after] / closes[before] - 1) * 100).dropna()
        moves[day] = {str(symbol): float(move) for symbol, move in percent.items()}
    return moves


def _stored(news: str, first: date, last: date) -> tuple[Article, ...]:
    """The articles that `save-news` stored for these days. A site can be silent for a day."""
    days = [first + timedelta(days=after) for after in range((last - first).days + 1)]
    filesystem, root = open_source(news)
    try:
        tables = _held(filesystem, root, days)
    except OSError as error:
        raise QuestionError(f"cannot read {news}: {_one_line(error)}") from error
    if not tables:
        raise QuestionError(
            f"no news from {first} to {last} in {news}: "
            f"run `uv run stock-prediction save-news --to {news}`"
        )
    # A site can change the date of an article and so bring it into two files; the first one counts
    found: dict[str, Article] = {}
    for day, table in tables.items():
        for article in _articles(table, f"{news}: {day}"):
            found.setdefault(article.url, article)
    return tuple(found.values())


def _change(percent: float) -> str:
    if percent == 0:
        return "không đổi"
    size = f"{abs(percent):.1f}".replace(".", ",")
    return f"{'tăng' if percent > 0 else 'giảm'} {size}%"


def _printable(text: str) -> str:
    """One line without characters that could change what a terminal shows."""
    kept = (letter for letter in text if letter.isspace() or unicodedata.category(letter)[0] != "C")
    return " ".join("".join(kept).split())
