"""Let a language model on an Ollama server choose the articles and the quotes.

The settings hold the digests of the models, because a score belongs to one model, and the same name
can mean another one tomorrow. An error never holds text of an article: it may end in a public log.
"""

import json
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from string import Formatter
from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from stock_prediction.data.sources import VN_TZ
from stock_prediction.moves.explain import MOST_REASONS, Article, Question, Reason, mentions
from stock_prediction.moves.questions import (
    Fields,
    QuestionError,
    _fields,
    _number,
    _text,
    _typed,
    _yaml,
)

# The first request loads the model into the graphics card
TIMEOUT = 300
BLOCK = 64
# Enough for a title and a summary; the server cuts a longer text
EMBEDDING_CONTEXT = 1024
# Similarities of real texts lie between 0 and 1, so an article that names the company comes first
NAMED = 1.0

PLACEHOLDERS = frozenset(
    {
        "symbol",
        "name",
        "business",
        "direction",
        "tone",
        "size",
        "session",
        "median",
        "down",
        "of",
        "articles",
    }
)

ANSWER = {
    "type": "object",
    "properties": {
        "reasons": {
            "type": "array",
            "maxItems": MOST_REASONS,
            "items": {
                "type": "object",
                "properties": {"article": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["article", "quote"],
            },
        }
    },
    "required": ["reasons"],
}


class ModelError(Exception):
    """The settings, the prompt, the server or its answer cannot be used."""


@dataclass(frozen=True)
class Weights:
    """A model on the server. The digest tells which files the name must stand for."""

    name: str
    digest: str


@dataclass(frozen=True)
class Settings:
    """`articles` is how many the model reads; `context` and `longest_answer` are in tokens."""

    model: Weights
    embedder: Weights
    articles: int
    context: int
    longest_answer: int
    temperature: float
    seed: int

    @classmethod
    def load(cls, path: Path) -> "Settings":
        where = str(path)
        try:
            fields = _fields(_yaml(path), where, tuple(cls.__dataclass_fields__))
            return cls(
                model=_weights(fields, "model", where),
                embedder=_weights(fields, "embedder", where),
                articles=_positive(fields, "articles", where),
                context=_positive(fields, "context", where),
                longest_answer=_positive(fields, "longest_answer", where),
                temperature=_number(fields, "temperature", where),
                seed=_typed(fields, "seed", int, where),
            )
        except QuestionError as error:
            raise ModelError(str(error)) from error


@dataclass(frozen=True)
class Prompt:
    """A text with every placeholder, checked before the first question is asked."""

    text: str

    def __post_init__(self) -> None:
        try:
            parts = list(Formatter().parse(self.text))
        except ValueError as error:
            raise ModelError(f"the prompt has a broken placeholder: {error}") from error
        # With its conversion and format, because neither is expected
        found = {
            name + (f"!{conversion}" if conversion else "") + (f":{form}" if form else "")
            for _, name, form, conversion in parts
            if name is not None
        }
        if unknown := sorted(found - PLACEHOLDERS):
            raise ModelError(f"the prompt has unknown placeholders: {', '.join(unknown)}")
        if missing := sorted(PLACEHOLDERS - found):
            raise ModelError(f"the prompt has no placeholder for: {', '.join(missing)}")

    @classmethod
    def load(cls, path: Path) -> "Prompt":
        try:
            return cls(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ModelError(f"cannot read {path}: {error}") from error

    def fill(self, question: Question, articles: Sequence[Article]) -> str:
        """The texts of the articles are only inserted, so braces in them mean nothing."""
        up = question.move > 0
        return self.text.format(
            symbol=question.company.symbol,
            name=question.company.name,
            business=question.company.business,
            direction=_direction(question),
            tone="tốt" if up else "xấu",
            size=abs(question.move),
            session=question.session.strftime("%d/%m/%Y"),
            median=question.median,
            down=question.down,
            of=question.of,
            articles="\n".join(
                f"[{number}] ({_moment(article)}) {_content(article)}"
                for number, article in enumerate(articles, start=1)
            ),
        )


@dataclass(frozen=True)
class Choice:
    """What the model answers: the number of an article in the prompt, counted from 1."""

    article: int
    quote: str


@dataclass(frozen=True)
class Tokens:
    prompt: int
    answer: int


@dataclass
class Search:
    """The choice of `given`, what the model reads, from this number of articles."""

    articles: int
    given: Sequence[Article] = ()


@dataclass
class Chat:
    """One request to the model. A server need not tell the tokens."""

    model: str
    prompt: str
    choices: Sequence[Choice] = ()
    tokens: Tokens | None = None


class Observer(Protocol):
    """Is told of each step. The results are in the step when the context ends without an error."""

    def __call__(self, step: Search | Chat, /) -> AbstractContextManager[object]: ...


class Ollama:
    """The requests to the server at the base address of the client."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def check(self, settings: Settings) -> None:
        """Refuse a server on which a name stands for other files than those of the settings."""
        path = "/api/tags"
        models = self._ask("GET", path).get("models")
        if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
            raise ModelError(f"{path}: the answer has no list of models")
        digests = {model.get("name"): model.get("digest") for model in models}
        for expected in (settings.model, settings.embedder):
            if expected.name not in digests:
                raise ModelError(f"{expected.name} is missing: run `ollama pull {expected.name}`")
            if (found := digests[expected.name]) != expected.digest:
                raise ModelError(
                    f"{expected.name} is another model: expected {expected.digest}, found {found}"
                )

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        """One vector of length 1 for each text."""
        vectors: list[list[float]] = []
        for block in batched(texts, BLOCK):
            body = {
                "model": model,
                "input": list(block),
                "truncate": True,
                "options": {"num_ctx": EMBEDDING_CONTEXT},
            }
            vectors += _vectors(self._ask("POST", "/api/embed", body), len(block))
        return vectors

    def chat(self, settings: Settings, message: str, step: Chat | None = None) -> list[Choice]:
        """`step` gets the number of tokens, also of an answer that cannot be used."""
        body = {
            "model": settings.model.name,
            "messages": [{"role": "user", "content": message}],
            "stream": False,
            "think": False,
            "format": ANSWER,
            "options": {
                "temperature": settings.temperature,
                "seed": settings.seed,
                "num_ctx": settings.context,
                "num_predict": settings.longest_answer,
            },
        }
        answer = self._ask("POST", "/api/chat", body)
        if step is not None:
            step.tokens = _tokens(answer)
        return _choices(answer)

    def _ask(self, method: str, path: str, body: object = None) -> dict[str, object]:
        try:
            answer = _send(self._client, method, path, body).json()
        except httpx.HTTPStatusError as error:
            # Without the body of the answer, which can repeat the request
            raise ModelError(f"{path}: status {error.response.status_code}") from error
        except httpx.HTTPError as error:
            host = self._client.base_url.host
            raise ModelError(f"{path}: no answer from {host}: {type(error).__name__}") from error
        except ValueError as error:
            raise ModelError(f"{path}: the answer is not JSON") from error
        if not isinstance(answer, dict):
            raise ModelError(f"{path}: the answer is not an object")
        return answer


class LanguageModel:
    """A chooser that shows the model the articles closest to the question."""

    def __init__(
        self, settings: Settings, prompt: Prompt, ollama: Ollama, watch: Observer = nullcontext
    ) -> None:
        self._settings = settings
        self._prompt = prompt
        self._ollama = ollama
        self._watch = watch
        # Questions about the same days share most of their articles
        self._known: dict[str, list[float]] = {}

    @property
    def name(self) -> str:
        return self._settings.model.name

    @property
    def digest(self) -> str:
        return self._settings.model.digest

    def __call__(self, question: Question, articles: Sequence[Article]) -> list[Reason]:
        search = Search(len(articles))
        with self._watch(search):
            search.given = self.search(question, articles)
        chat = Chat(self.name, self._prompt.fill(question, search.given))
        with self._watch(chat):
            chat.choices = self._ollama.chat(self._settings, chat.prompt, chat)
        return [Reason(_url(choice.article, search.given), choice.quote) for choice in chat.choices]

    def search(self, question: Question, articles: Sequence[Article]) -> list[Article]:
        """The articles for the model, oldest first."""
        best = list(articles)
        if len(best) > self._settings.articles:
            vectors = self._embed([_content(article) for article in best])
            [wanted] = self._embed([_wanted(question)])
            scores = [
                math.sumprod(vector, wanted) + NAMED * mentions(article, question.company)
                for article, vector in zip(best, vectors, strict=True)
            ]
            order = sorted(range(len(best)), key=lambda index: scores[index], reverse=True)
            best = [best[index] for index in order[: self._settings.articles]]
        return sorted(best, key=lambda article: (article.published_at, article.url))

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        new = [text for text in dict.fromkeys(texts) if text not in self._known]
        vectors = self._ollama.embed(self._settings.embedder.name, new)
        self._known.update(zip(new, vectors, strict=True))
        return [self._known[text] for text in texts]


def _is_temporary(error: BaseException) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    # Who does not answer in five minutes is stuck, and waiting twice more would not help
    return isinstance(error, httpx.TransportError) and not isinstance(error, httpx.ReadTimeout)


@retry(
    retry=retry_if_exception(_is_temporary),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=5),
    reraise=True,
)
def _send(client: httpx.Client, method: str, path: str, body: object) -> httpx.Response:
    response = client.request(method, path, json=body, timeout=TIMEOUT)
    response.raise_for_status()
    return response


def _vectors(answer: Mapping[str, object], count: int) -> list[list[float]]:
    vectors = answer.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ModelError(f"/api/embed: the answer does not have {count} vectors")
    for vector in vectors:
        numbers = isinstance(vector, list) and all(isinstance(x, int | float) for x in vector)
        if not numbers or not vector or len(vector) != len(vectors[0]):
            raise ModelError("/api/embed: a vector is not a list of numbers of the same length")
    return vectors


def _tokens(answer: Mapping[str, object]) -> Tokens | None:
    """Only for the trace, so an answer without them is still a good one."""
    prompt, written = answer.get("prompt_eval_count"), answer.get("eval_count")
    if not isinstance(prompt, int) or not isinstance(written, int):
        return None
    return Tokens(prompt, written)


def _choices(answer: Mapping[str, object]) -> list[Choice]:
    if (reason := answer.get("done_reason")) != "stop":
        raise ModelError(f"/api/chat: the answer is not complete, it ended with {reason}")
    message = answer.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    try:
        raw = json.loads(content) if isinstance(content, str) else None
    except ValueError as error:
        raise ModelError("/api/chat: the model did not write JSON") from error
    reasons = raw.get("reasons") if isinstance(raw, dict) else None
    if not isinstance(reasons, list) or len(reasons) > MOST_REASONS:
        raise ModelError("/api/chat: the answer of the model does not fit the schema")
    return [_choice(entry) for entry in reasons]


def _choice(entry: object) -> Choice:
    article, quote = (
        (entry.get("article"), entry.get("quote")) if isinstance(entry, dict) else (None, None)
    )
    # For Python True is an int
    if not isinstance(article, int) or isinstance(article, bool) or not isinstance(quote, str):
        raise ModelError("/api/chat: a reason of the model does not fit the schema")
    return Choice(article, quote)


def _url(number: int, given: Sequence[Article]) -> str:
    """An address that no article has for a number outside the list: an unknown source."""
    return given[number - 1].url if 1 <= number <= len(given) else f"article {number}"


def _wanted(question: Question) -> str:
    """What the search looks for."""
    company = question.company
    about = f"Tin về {company.name} hoặc ngành {company.business}"
    return f"{about} làm giá cổ phiếu {_direction(question)}"


def _direction(question: Question) -> str:
    return "tăng" if question.move > 0 else "giảm"


def _content(article: Article) -> str:
    return f"{article.title}. {article.summary}"


def _moment(article: Article) -> str:
    return article.published_at.astimezone(VN_TZ).strftime("%d/%m %H:%M")


def _weights(fields: Fields, name: str, where: str) -> Weights:
    where = f"{where}: {name}"
    of_model = _fields(fields[name], where, ("name", "digest"))
    digest = _text(of_model, "digest", where)
    if not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ModelError(f"{where}: digest must have 64 hex digits")
    return Weights(_text(of_model, "name", where), digest.lower())


def _positive(fields: Fields, name: str, where: str) -> int:
    value = _typed(fields, name, int, where)
    if value < 1:
        raise ModelError(f"{where}: {name} must be at least 1")
    return value
