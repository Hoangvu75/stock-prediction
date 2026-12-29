import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from string import Formatter
from typing import Any

import httpx
import pytest
import yaml

from stock_prediction.moves import model
from stock_prediction.moves.explain import Answer, Article, Reason, explain
from stock_prediction.moves.model import (
    Chat,
    Choice,
    LanguageModel,
    ModelError,
    Prompt,
    Search,
    Settings,
    Tokens,
)
from tests.moves import BEFORE, ROOT, SESSION, article, at, question, write_yaml
from tests.moves.fake_ollama import (
    EMBEDDER,
    MODEL,
    PROMPT,
    SETTINGS,
    FakeOllama,
    said,
    write_model_files,
)

PRIVATE = "Private words of an article"
WANTED = "Tin về Biển Xanh hoặc ngành hàng không làm giá cổ phiếu giảm"


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model._send.retry, "sleep", lambda _: None)


def language_model(server: FakeOllama, articles: int = 10) -> LanguageModel:
    return LanguageModel(replace(SETTINGS, articles=articles), PROMPT, server.ollama())


def many(count: int) -> list[Article]:
    """Articles that name no company, one per minute, oldest first."""
    return [
        article(f"u{number}", f"Title {number}", "Text", at(SESSION, 9, number))
        for number in range(count)
    ]


def message(ask: Callable[[], object]) -> str:
    with pytest.raises(ModelError) as error:
        ask()
    text = str(error.value)
    assert "\n" not in text
    assert len(text) < 250
    assert PRIVATE not in text
    return text


# Settings


def test_the_settings_have_every_field(tmp_path: Path) -> None:
    write_model_files(tmp_path)

    assert Settings.load(tmp_path / "moves/settings.yaml") == SETTINGS


def test_the_committed_settings_load() -> None:
    settings = Settings.load(ROOT / "moves/settings.yaml")

    assert settings.model.name
    assert settings.articles == 10


def test_a_digest_in_capital_letters_is_the_same(tmp_path: Path) -> None:
    write_model_files(tmp_path)
    path = tmp_path / "moves/settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["model"]["digest"] = raw["model"]["digest"].upper()

    assert Settings.load(write_yaml(path, raw)) == SETTINGS


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda raw: raw.pop("seed"), "missing seed"),
        (lambda raw: raw.update(top=3), "unknown top"),
        (lambda raw: raw["model"].pop("digest"), "model: missing digest"),
        (lambda raw: raw["embedder"].update(size=3), "embedder: unknown size"),
        (lambda raw: raw.update(model="gemma"), "model: must have the fields name, digest"),
        (lambda raw: raw["model"].update(name=7), "name must be of type str"),
        (lambda raw: raw["model"].update(digest=7), "digest must be of type str"),
        (lambda raw: raw["model"].update(digest="a" * 63), "digest must have 64 hex digits"),
        (lambda raw: raw["model"].update(digest="a" * 65), "digest must have 64 hex digits"),
        (lambda raw: raw["model"].update(digest="g" * 64), "digest must have 64 hex digits"),
        (lambda raw: raw["model"].update(digest="a" * 64 + "\n"), "must have 64 hex digits"),
        (lambda raw: raw.update(articles="10"), "articles must be of type int"),
        (lambda raw: raw.update(articles=True), "articles must be of type int"),
        (lambda raw: raw.update(articles=0), "articles must be at least 1"),
        (lambda raw: raw.update(context=8192.5), "context must be of type int"),
        (lambda raw: raw.update(longest_answer=-1), "longest_answer must be at least 1"),
        (lambda raw: raw.update(temperature="cold"), "temperature must be a number"),
        (lambda raw: raw.update(seed=None), "seed must be of type int"),
    ],
)
def test_broken_settings_are_refused(
    change: Callable[[dict[str, Any]], object], expected: str, tmp_path: Path
) -> None:
    write_model_files(tmp_path)
    path = tmp_path / "moves/settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    write_yaml(path, raw)

    assert expected in message(lambda: Settings.load(path))


@pytest.mark.parametrize("text", [None, "model: ["])
def test_unreadable_settings_are_refused(text: str | None, tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")

    with pytest.raises(ModelError, match="cannot read"):
        Settings.load(path)


# Prompt


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda text: text + "{other}", "unknown placeholders: other"),
        (lambda text: text + "{}", "unknown placeholders"),
        (lambda text: text + "{name.upper}", "unknown placeholders: name.upper"),
        (lambda text: text + "{size:.1f}", "unknown placeholders: size:.1f"),
        (lambda text: text + "{name!r}", "unknown placeholders: name!r"),
        (lambda text: text.replace("{articles}", ""), "no placeholder for: articles"),
        (lambda text: "", "no placeholder for: articles, business"),
        (lambda text: text + "{", "broken placeholder"),
        (lambda text: text + "}", "broken placeholder"),
    ],
)
def test_a_broken_prompt_is_refused_when_it_is_loaded(
    change: Callable[[str], str], expected: str, tmp_path: Path
) -> None:
    path = tmp_path / "prompt.txt"
    path.write_text(change(PROMPT.text), encoding="utf-8")

    assert expected in message(lambda: Prompt.load(path))


def test_a_missing_prompt_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="cannot read"):
        Prompt.load(tmp_path / "prompt.txt")


def test_the_committed_prompt_has_every_placeholder_and_no_other() -> None:
    """Its words may change without a change here."""
    prompt = Prompt.load(ROOT / "moves/prompt.txt")

    found = {name for _, name, _, _ in Formatter().parse(prompt.text) if name is not None}
    assert found == model.PLACEHOLDERS
    # Doubled braces are no placeholder, and would reach the model as {name}
    assert re.findall(r"\{\w*\}", prompt.fill(question(), [article()])) == []


def test_the_prompt_has_the_move_the_market_and_numbered_articles() -> None:
    first = article("a", "One", "First", at(BEFORE, 19, 5))
    second = article("b", "Two", "", at(SESSION, 9, 40))

    text = PROMPT.fill(question(first, second, move=-6.2, median=-0.3), [first, second])

    assert text == (
        "XFLY (Biển Xanh, hàng không) giảm 6.2% on 10/03/2027, tone xấu.\n"
        "Market: -0.3%, 18 of 33.\n"
        "[1] (09/03 19:05) One. First\n"
        "[2] (10/03 09:40) Two. \n"
        "End.\n"
    )


@pytest.mark.parametrize(
    ("move", "words"), [(0.1, ("tăng 0.1%", "tone tốt")), (0.0, ("giảm 0.0%", "tone xấu"))]
)
def test_a_move_of_zero_counts_as_a_fall(move: float, words: tuple[str, str]) -> None:
    text = PROMPT.fill(question(move=move), [])

    assert all(word in text for word in words)


def test_braces_in_an_article_are_only_text() -> None:
    source = article("a", "{symbol} {0} {", "}} {other}")
    server = FakeOllama((1, "{symbol} {0} {"))

    answer = explain(question(source), language_model(server))

    assert "{symbol} {0} {. }} {other}" in server.prompts[0]
    assert answer == Answer((Reason("a", "{symbol} {0} {"),), ())


# Server


def test_the_check_accepts_exactly_the_models_of_the_settings() -> None:
    server = FakeOllama()
    server.digests["other:latest"] = "b" * 64

    server.ollama().check(SETTINGS)

    assert [(sent.method, sent.url.path) for sent in server.requests] == [("GET", "/api/tags")]


@pytest.mark.parametrize("weights", [MODEL, EMBEDDER])
def test_a_missing_model_says_how_to_get_it(weights: model.Weights) -> None:
    server = FakeOllama()
    del server.digests[weights.name]

    text = message(lambda: server.ollama().check(SETTINGS))

    assert f"run `ollama pull {weights.name}`" in text


@pytest.mark.parametrize("weights", [MODEL, EMBEDDER])
def test_another_digest_says_what_was_expected_and_found(weights: model.Weights) -> None:
    server = FakeOllama()
    server.digests[weights.name] = "f" * 64

    text = message(lambda: server.ollama().check(SETTINGS))

    assert weights.name in text
    assert f"expected {weights.digest}, found {'f' * 64}" in text


@pytest.mark.parametrize("body", [{}, {"models": None}, {"models": ["made-up:1b"]}])
def test_a_list_of_models_that_is_none_is_refused(body: object) -> None:
    server = FakeOllama(broken={"/api/tags": httpx.Response(200, json=body)})

    assert "no list of models" in message(lambda: server.ollama().check(SETTINGS))


def test_the_request_of_a_chat() -> None:
    server = FakeOllama((2, "words"))

    choices = server.ollama().chat(SETTINGS, "Question")

    assert choices == [Choice(2, "words")]
    assert server.bodies("/api/chat") == [
        {
            "model": "made-up:1b",
            "messages": [{"role": "user", "content": "Question"}],
            "stream": False,
            "think": False,
            "format": {
                "type": "object",
                "properties": {
                    "reasons": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "properties": {
                                "article": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": ["article", "quote"],
                        },
                    }
                },
                "required": ["reasons"],
            },
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 500},
        }
    ]
    assert server.requests[0].extensions["timeout"]["read"] == 300


@pytest.mark.parametrize(("count", "blocks"), [(0, []), (64, [64]), (65, [64, 1])])
def test_texts_are_embedded_in_blocks(count: int, blocks: list[int]) -> None:
    server = FakeOllama(vector=lambda text: [float(text)])
    texts = [str(number) for number in range(count)]

    vectors = server.ollama().embed("vectors:latest", texts)

    assert vectors == [[float(number)] for number in range(count)]
    assert [len(block) for block in server.embedded] == blocks
    for body in server.bodies("/api/embed"):
        del body["input"]
        assert body == {
            "model": "vectors:latest",
            "truncate": True,
            "options": {"num_ctx": 1024},
        }


def chat(server: FakeOllama) -> Callable[[], object]:
    return lambda: server.ollama().chat(SETTINGS, PRIVATE)


def embed(server: FakeOllama) -> Callable[[], object]:
    return lambda: server.ollama().embed("vectors:latest", [PRIVATE, "Other"])


@pytest.mark.parametrize(
    ("answer", "attempts", "expected"),
    [
        (httpx.Response(500, text=PRIVATE), 3, "status 500"),
        (httpx.Response(503, text=PRIVATE), 3, "status 503"),
        (httpx.Response(400, text=PRIVATE), 1, "status 400"),
        (httpx.Response(404, text=PRIVATE), 1, "status 404"),
        (httpx.Response(429, text=PRIVATE), 1, "status 429"),
        (httpx.Response(302, headers={"Location": "/other"}), 1, "status 302"),
        (httpx.ConnectError(PRIVATE), 3, "no answer from ollama.test: ConnectError"),
        (httpx.ReadTimeout(PRIVATE), 1, "no answer from ollama.test: ReadTimeout"),
        (httpx.DecodingError(PRIVATE), 1, "no answer from ollama.test: DecodingError"),
        (httpx.Response(200, text=PRIVATE), 1, "not JSON"),
        (httpx.Response(200, json=[PRIVATE]), 1, "not an object"),
    ],
)
@pytest.mark.parametrize(("path", "ask"), [("/api/chat", chat), ("/api/embed", embed)])
def test_a_request_is_repeated_only_when_it_can_help(
    path: str,
    ask: Callable[[FakeOllama], Callable[[], object]],
    answer: httpx.Response | Exception,
    attempts: int,
    expected: str,
) -> None:
    server = FakeOllama(broken={path: answer})

    text = message(ask(server))

    assert text.startswith(f"{path}: ")
    assert expected in text
    assert len(server.requests) == attempts


def test_a_server_that_comes_back_is_used() -> None:
    server = FakeOllama((1, "words"), broken={"/api/chat": httpx.Response(503)})

    def handle(request: httpx.Request) -> httpx.Response:
        if len(server.requests) == 2:
            server.broken.clear()
        return server.handle(request)

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://ollama.test")

    assert model.Ollama(client).chat(SETTINGS, "Question") == [Choice(1, "words")]
    assert len(server.requests) == 3


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (said('{"reasons": []}', "length"), "not complete, it ended with length"),
        (said('{"reasons": []}', None), "not complete"),
        (httpx.Response(200, json={"done_reason": "stop"}), "does not fit"),
        (httpx.Response(200, json={"done_reason": "stop", "message": PRIVATE}), "does not fit"),
        (said(None), "does not fit"),
        (said(PRIVATE), "did not write JSON"),
        (said(f'{{"reasons": [{{"article": 1, "quote": "{PRIVATE}'), "did not write JSON"),
        (said(f'["{PRIVATE}"]'), "does not fit"),
        (said("{}"), "does not fit"),
        (said(f'{{"reasons": "{PRIVATE}"}}'), "does not fit"),
        (said(f'{{"reasons": ["{PRIVATE}"]}}'), "does not fit"),
        (said(f'{{"reasons": [{{"quote": "{PRIVATE}"}}]}}'), "does not fit"),
        (said('{"reasons": [{"article": 1}]}'), "does not fit"),
        (said(f'{{"reasons": [{{"article": "1", "quote": "{PRIVATE}"}}]}}'), "does not fit"),
        (said(f'{{"reasons": [{{"article": true, "quote": "{PRIVATE}"}}]}}'), "does not fit"),
        (said(f'{{"reasons": [{{"article": 1.5, "quote": "{PRIVATE}"}}]}}'), "does not fit"),
        (said('{"reasons": [{"article": 1, "quote": 1}]}'), "does not fit"),
        (said(json.dumps({"reasons": [{"article": 1, "quote": PRIVATE}] * 3})), "does not fit"),
    ],
)
def test_an_answer_that_cannot_be_used_is_an_error(answer: httpx.Response, expected: str) -> None:
    server = FakeOllama(broken={"/api/chat": answer})

    assert expected in message(chat(server))
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("vectors", "expected"),
    [
        (None, "does not have 2 vectors"),
        ([[1.0]], "does not have 2 vectors"),
        ([[1.0]] * 3, "does not have 2 vectors"),
        ([[1.0], PRIVATE], "not a list of numbers"),
        ([[1.0], [PRIVATE]], "not a list of numbers"),
        ([[], []], "not a list of numbers"),
        ([[1.0], [1.0, 2.0]], "not a list of numbers of the same length"),
    ],
)
def test_vectors_that_cannot_be_used_are_an_error(vectors: object, expected: str) -> None:
    answer = httpx.Response(200, json={"embeddings": vectors})
    server = FakeOllama(broken={"/api/embed": answer})

    assert expected in message(embed(server))
    assert len(server.requests) == 1


# Chooser


def test_the_numbers_of_the_model_become_addresses() -> None:
    server = FakeOllama((2, "Title 1"), (1, "Title 0"))

    reasons = language_model(server)(question(), many(3))

    assert reasons == [Reason("u1", "Title 1"), Reason("u0", "Title 0")]


class Watcher:
    """Keeps every step as it was when its context began and when it ended."""

    def __init__(self) -> None:
        self.began: list[Search | Chat] = []
        self.ended: list[Search | Chat] = []

    @contextmanager
    def __call__(self, step: Search | Chat, /) -> Iterator[None]:
        self.began.append(replace(step))
        try:
            yield
        finally:
            self.ended.append(step)


def test_an_observer_is_told_of_the_search_and_of_the_chat() -> None:
    server = FakeOllama((2, "Title 1"), tokens=(812, 34))
    watcher = Watcher()
    settings = replace(SETTINGS, articles=2)

    LanguageModel(settings, PROMPT, server.ollama(), watcher)(question(), many(3))

    [prompt] = server.prompts
    assert watcher.began == [Search(3), Chat("made-up:1b", prompt)]
    assert watcher.ended == [
        Search(3, many(2)),
        Chat("made-up:1b", prompt, [Choice(2, "Title 1")], Tokens(812, 34)),
    ]


@pytest.mark.parametrize(
    ("answer", "tokens"),
    [
        (httpx.Response(500), None),
        (said("Not JSON"), None),
        (said("Not JSON", prompt_eval_count=812), None),
        (said("Not JSON", prompt_eval_count="812", eval_count=34), None),
        (said("Not JSON", prompt_eval_count=812, eval_count=34), Tokens(812, 34)),
    ],
)
def test_an_observer_is_told_of_a_chat_that_fails(
    answer: httpx.Response, tokens: Tokens | None
) -> None:
    server = FakeOllama(broken={"/api/chat": answer})
    watcher = Watcher()

    message(lambda: LanguageModel(SETTINGS, PROMPT, server.ollama(), watcher)(question(), many(1)))

    assert watcher.ended[1:] == [Chat("made-up:1b", server.prompts[0], (), tokens)]


@pytest.mark.parametrize("number", [0, -1, 11, 10**30])
def test_a_number_outside_the_list_is_an_unknown_source(number: int) -> None:
    """Ten articles are given of the twelve, so 11 is no article although the question has it."""
    server = FakeOllama((number, "Title 1"), (10, "Title"))
    choose = language_model(server)
    asked = question(*many(12))

    assert choose(asked, asked.articles)[0] == Reason(f"article {number}", "Title 1")
    answer = explain(asked, choose)
    assert answer.corrections == ("unknown source",)
    assert len(answer.reasons) == 1


def test_few_articles_are_all_given_without_a_search() -> None:
    server = FakeOllama()

    given = language_model(server).search(question(), many(10)[::-1])

    assert given == many(10)
    assert server.requests == []


def test_the_most_similar_articles_are_given_oldest_first() -> None:
    likeness = {"Title 0. Text": 0.1, "Title 1. Text": 0.8, "Title 2. Text": 0.2}
    likeness |= {"Title 3. Text": 0.9, WANTED: 1.0}
    server = FakeOllama(vector=lambda text: [likeness[text], 0.0])

    language_model(server, articles=2)(question(), many(4))

    assert server.embedded == [[*list(likeness)[:4]], [WANTED]]
    assert (
        "\n[1] (10/03 09:01) Title 1. Text\n[2] (10/03 09:03) Title 3. Text\n"
        in (server.prompts[0])
    )
    assert "[3]" not in server.prompts[0]


def test_the_name_of_the_company_beats_any_similarity() -> None:
    named = article("named", "XFLY", published_at=at(SESSION, 8))
    server = FakeOllama(vector=lambda text: [0.01 if text == "XFLY. " else 1.0])

    given = language_model(server, articles=2).search(question(), [named, *many(3)])

    assert given == [named, many(3)[0]]


def test_among_named_articles_the_similarity_decides() -> None:
    named = [article(f"n{number}", f"XFLY {number}") for number in range(3)]
    server = FakeOllama(vector=lambda text: [0.9 if text == "XFLY 1. " else 0.5])

    assert language_model(server, articles=1).search(question(), named) == [named[1]]


@pytest.mark.parametrize(("move", "word"), [(1.0, "tăng"), (-1.0, "giảm"), (0.0, "giảm")])
def test_the_search_asks_for_the_direction(move: float, word: str) -> None:
    server = FakeOllama()

    language_model(server, articles=1).search(question(move=move), many(2))

    assert server.embedded[-1] == [
        f"Tin về Biển Xanh hoặc ngành hàng không làm giá cổ phiếu {word}"
    ]


def test_a_text_is_embedded_once() -> None:
    server = FakeOllama()
    choose = language_model(server, articles=1)
    twin = article("twin", "Title 0", "Text")

    choose.search(question(), [*many(2), twin])
    choose.search(question(), many(3))

    assert server.embedded == [["Title 0. Text", "Title 1. Text"], [WANTED], ["Title 2. Text"]]
