"""A made-up Ollama server that keeps every request."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from stock_prediction.moves.model import Ollama, Prompt, Settings, Weights
from tests.moves import write_yaml

MODEL = Weights("made-up:1b", "a" * 64)
EMBEDDER = Weights("vectors:latest", "0123456789abcdef" * 4)
SETTINGS = Settings(
    model=MODEL,
    embedder=EMBEDDER,
    articles=10,
    context=8192,
    longest_answer=500,
    temperature=0,
    seed=0,
)
# Not the real one, so that a change of its words breaks no test
PROMPT = Prompt(
    "{symbol} ({name}, {business}) {direction} {size}% on {session}, tone {tone}.\n"
    "Market: {median}%, {down} of {of}.\n"
    "{articles}\n"
    "End.\n"
)


def write_model_files(folder: Path) -> None:
    """The settings and the prompt, where the command looks for them."""
    write_yaml(
        folder / "moves/settings.yaml",
        {
            "model": {"name": MODEL.name, "digest": MODEL.digest},
            "embedder": {"name": EMBEDDER.name, "digest": EMBEDDER.digest},
            "articles": 10,
            "context": 8192,
            "longest_answer": 500,
            "temperature": 0,
            "seed": 0,
        },
    )
    (folder / "moves/prompt.txt").write_text(PROMPT.text, encoding="utf-8")


class FakeOllama:
    """`reasons` is what the model answers, and `vector` gives the vector of a text.

    `broken` has an answer or an error for a path, in place of the good answer. `tokens` are those
    of the prompt and of the answer.
    """

    def __init__(
        self,
        *reasons: tuple[int, str],
        vector: Callable[[str], list[float]] = lambda text: [1.0, 0.0],
        broken: dict[str, httpx.Response | Exception] | None = None,
        tokens: tuple[int, int] | None = None,
    ) -> None:
        self.reasons = [{"article": article, "quote": quote} for article, quote in reasons]
        self.vector = vector
        self.broken = broken or {}
        names = ("prompt_eval_count", "eval_count")
        self.counts = dict(zip(names, tokens, strict=True)) if tokens else {}
        self.digests = {MODEL.name: MODEL.digest, EMBEDDER.name: EMBEDDER.digest}
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        broken = self.broken.get(path)
        if isinstance(broken, Exception):
            raise broken
        if broken is not None:
            return broken
        match request.method, path:
            case "GET", "/api/tags":
                models = [{"name": name, "digest": found} for name, found in self.digests.items()]
                return httpx.Response(200, json={"models": models})
            case "POST", "/api/embed":
                texts = json.loads(request.content)["input"]
                return httpx.Response(200, json={"embeddings": [self.vector(x) for x in texts]})
            case "POST", "/api/chat":
                return said(json.dumps({"reasons": self.reasons}), **self.counts)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(self.handle), base_url="http://ollama.test:11434"
        )

    def ollama(self) -> Ollama:
        return Ollama(self.client())

    def bodies(self, path: str) -> list[Any]:
        return [
            json.loads(request.content) for request in self.requests if request.url.path == path
        ]

    @property
    def embedded(self) -> list[list[str]]:
        """The texts of each request for vectors."""
        return [body["input"] for body in self.bodies("/api/embed")]

    @property
    def prompts(self) -> list[str]:
        return [body["messages"][0]["content"] for body in self.bodies("/api/chat")]


def said(content: object, done_reason: object = "stop", **counts: object) -> httpx.Response:
    message = {"role": "assistant", "content": content}
    return httpx.Response(200, json={"message": message, "done_reason": done_reason, **counts})
