"""Made-up questions for the tests of this package."""

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

from stock_prediction.data.sources import VN_TZ
from stock_prediction.moves.explain import Article, Company, Question

ROOT = Path(__file__).parents[2]
BEFORE = date(2027, 3, 9)
SESSION = date(2027, 3, 10)
COMPANY = Company("XFLY", "Biển Xanh", ("Biển Xanh", "MB"), "hàng không")
# A real question of a small index: AAA, BBB and CCC are members on the session, DDD is not any more
MEMBERS = ["AAA", "BBB", "CCC"]
RIGHT = "https://alpha.test/right"
NEUTRAL = "https://alpha.test/neutral"
OTHER = "https://alpha.test/other"


def at(day: date, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=VN_TZ)


def article(
    url: str = "a",
    title: str = "Made-up title",
    summary: str = "",
    published_at: datetime | None = None,
) -> Article:
    return Article(url, title, summary, published_at or at(SESSION, 9))


def question(*articles: Article, move: float = -6.2, median: float = -0.3) -> Question:
    return Question(
        id="made-up",
        company=COMPANY,
        session=SESSION,
        previous_session=BEFORE,
        move=move,
        median=median,
        down=18,
        of=33,
        articles=articles,
    )


def news_table() -> pd.DataFrame:
    rows = [
        (RIGHT, "AAA loses its largest customer", "The index is VN-Index", at(SESSION, 9)),
        (NEUTRAL, "VN-Index falls", "Made-up summary", at(SESSION, 10)),
        (OTHER, "Made-up title", "VN-Index and AAA", at(SESSION, 11)),
    ]
    table = pd.DataFrame(rows, columns=["url", "title", "summary", "published_at"])
    table["published_at"] = table["published_at"].dt.tz_convert("UTC")
    return table


def sessions_table() -> pd.DataFrame:
    rows = [
        (BEFORE, "AAA", 1.0),
        (SESSION, "AAA", -5.0),
        (SESSION, "BBB", -1.0),
        (SESSION, "CCC", 0.0),
        (SESSION, "DDD", -9.0),
        # A session that came later must not become the one before
        (date(2027, 3, 11), "AAA", 2.0),
    ]
    table = pd.DataFrame(rows, columns=["date", "symbol", "move"])
    table["date"] = pd.to_datetime(table["date"])
    return table


def real_question() -> dict[str, object]:
    return {
        "id": "aaa-day",
        "kind": "cause",
        "symbol": "AAA",
        "session": SESSION,
        "right": [RIGHT],
        "why": "Made up",
    }


def write_yaml(path: Path, content: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
    return path


def write_table(path: Path, table: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path


def write_real(folder: Path, *questions: object) -> None:
    """Every file that the real questions need, where the command looks for it."""
    write_yaml(
        folder / "moves/real.yaml",
        {"neutral": ["VN-Index", "ch(ứ|u)ng"], "questions": list(questions) or [real_question()]},
    )
    companies = {symbol: {"names": [], "business": "bank"} for symbol in [*MEMBERS, "DDD", "EEE"]}
    companies["AAA"] = {"names": ["Triple A", "3A"], "business": "bank"}
    write_yaml(folder / "config/companies.yaml", companies)
    write_yaml(
        folder / "config/universe.yaml",
        {
            "index": "VN30",
            "size": 3,
            "base": {"effective_from": date(2027, 1, 4), "symbols": ["AAA", "BBB", "DDD"]},
            "changes": [{"effective_from": SESSION, "add": ["CCC"], "remove": ["DDD"]}],
        },
    )
    write_table(folder / "data/moves/news.parquet", news_table())
    write_table(folder / "data/moves/sessions.parquet", sessions_table())
