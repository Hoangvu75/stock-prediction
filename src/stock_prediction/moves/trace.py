"""Keep in MLflow how a language model came to each answer.

An answer is worth more than its trace: when MLflow is away there is a warning, and no trace.
"""

import hashlib
import logging
import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import mlflow
from mlflow.entities import SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

from stock_prediction.data.sources import VN_TZ
from stock_prediction.moves.explain import Answer, Question, explain
from stock_prediction.moves.model import Chat, LanguageModel, Search
from stock_prediction.tracking import image_commit

logger = logging.getLogger(__name__)

EXPERIMENT = "explain-moves"


class Tracer:
    """One trace for each question. The model must have this object as its observer.

    `experiment_id` is where MLflow keeps the traces, or None when it cannot be used.
    """

    def __init__(self, prompt: Path) -> None:
        self._prompt = prompt
        self._started: list[str] = []
        # Otherwise MLflow asks for minutes when its server is away
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        # Its errors can repeat a request, and so the text of an article; `finish` warns instead
        logging.getLogger("mlflow.tracing.export").setLevel(logging.CRITICAL)
        self.experiment_id = _experiment_id()

    def explain(self, question: Question, choose: LanguageModel) -> tuple[Answer, str | None]:
        """The answer, and the number of its trace. Whether that arrived is known at the end."""
        if self.experiment_id is None:
            return explain(question, choose), None
        with mlflow.start_span("explain", span_type=SpanType.CHAIN) as span:
            self._started.append(span.trace_id)
            mlflow.update_current_trace(tags=self._tags(question, choose))
            span.set_inputs(
                {
                    "symbol": question.company.symbol,
                    "session": question.session.isoformat(),
                    "move": question.move,
                    "median": question.median,
                    "down": question.down,
                    "of": question.of,
                }
            )
            answer = explain(question, choose)
            span.set_outputs(
                {
                    "reasons": [asdict(reason) for reason in answer.reasons],
                    "corrections": list(answer.corrections),
                }
            )
            mlflow.update_current_trace(
                tags={
                    "reason": "yes" if answer.reasons else "no",
                    "corrections": str(len(answer.corrections)),
                }
            )
        return answer, span.trace_id

    def __call__(self, step: Search | Chat, /) -> AbstractContextManager[object]:
        if self.experiment_id is None:
            return nullcontext()
        return _searching(step) if isinstance(step, Search) else _asking(step)

    def finish(self) -> frozenset[str]:
        """Wait for the export in the background, then ask MLflow which traces it has."""
        if not self._started:
            return frozenset()
        mlflow.flush_trace_async_logging()
        arrived = _arrived(self._started)
        if missing := sum(trace_id not in arrived for trace_id in self._started):
            logger.warning("%d of %d traces did not reach MLflow", missing, len(self._started))
        return arrived

    def _tags(self, question: Question, choose: LanguageModel) -> dict[str, str]:
        prompt = hashlib.md5(self._prompt.read_bytes(), usedforsecurity=False).hexdigest()
        tags = {
            "symbol": question.company.symbol,
            "session": question.session.isoformat(),
            "model": choose.name,
            "model_digest": choose.digest[:12],
            "prompt": prompt[:12],
        }
        if commit := image_commit():
            tags["commit"] = commit
        return tags


def _experiment_id() -> str | None:
    try:
        experiment = mlflow.set_experiment(EXPERIMENT)
    except Exception as error:
        logger.warning("no traces, because MLflow cannot be used: %s", type(error).__name__)
        return None
    return str(experiment.experiment_id)


@contextmanager
def _searching(step: Search) -> Iterator[None]:
    with mlflow.start_span("search", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"articles": step.articles})
        yield
        span.set_outputs(
            [
                {
                    "number": number,
                    "url": article.url,
                    "title": article.title,
                    "published_at": article.published_at.astimezone(VN_TZ).isoformat(),
                }
                for number, article in enumerate(step.given, start=1)
            ]
        )


@contextmanager
def _asking(step: Chat) -> Iterator[None]:
    with mlflow.start_span("ask", span_type=SpanType.CHAT_MODEL) as span:
        # In this form the page shows it as a chat
        span.set_inputs({"messages": [{"role": "user", "content": step.prompt}]})
        span.set_attribute(SpanAttributeKey.MODEL, step.model)
        start = monotonic()
        try:
            yield
            span.set_outputs({"choices": [asdict(choice) for choice in step.choices]})
        finally:
            # Also of an answer that cannot be used
            span.set_attribute("seconds", round(monotonic() - start, 3))
            if step.tokens is not None:
                usage = {
                    TokenUsageKey.INPUT_TOKENS: step.tokens.prompt,
                    TokenUsageKey.OUTPUT_TOKENS: step.tokens.answer,
                    TokenUsageKey.TOTAL_TOKENS: step.tokens.prompt + step.tokens.answer,
                }
                span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage)


def _arrived(trace_ids: list[str]) -> frozenset[str]:
    client = mlflow.MlflowClient()
    found: set[str] = set()
    for trace_id in trace_ids:
        try:
            client.get_trace(trace_id, display=False)
        except Exception as error:
            if getattr(error, "error_code", None) == "RESOURCE_DOES_NOT_EXIST":
                continue
            # A server that went away would cost the same waiting for every other trace
            break
        found.add(trace_id)
    return frozenset(found)
