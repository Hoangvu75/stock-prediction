import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC
from pathlib import Path

import mlflow
import pytest
from mlflow.entities import Trace

from stock_prediction.moves import command
from stock_prediction.moves.explain import Answer, Reason, explain
from stock_prediction.moves.model import LanguageModel, ModelError
from stock_prediction.moves.trace import Tracer
from tests.moves import ROOT, SESSION, article, at, question
from tests.moves.fake_ollama import MODEL, PROMPT, SETTINGS, FakeOllama, said
from tests.moves.test_command import failure, serve

PROMPT_FILE = ROOT / "moves/prompt.txt"
AWAY = "http://127.0.0.1:9"

Traces = Callable[[], list[Trace]]

LATE = article("https://alpha.test/late", "Biển Xanh lỗ", "Lỗ 5 tỷ.", at(SESSION, 16))
# In UTC, as the stored news is; a trace shows Vietnam time
EARLY = article("https://alpha.test/early", "Giá dầu tăng", "Text", at(SESSION, 8).astimezone(UTC))
# After the last hour that counts
IGNORED = article("https://alpha.test/ignored", "Too late", "", at(SESSION, 22))
ASKED = question(LATE, IGNORED, EARLY)


def traced(server: FakeOllama) -> tuple[Answer, str | None, frozenset[str]]:
    tracer = Tracer(PROMPT_FILE)
    choose = LanguageModel(SETTINGS, PROMPT, server.ollama(), tracer)
    answer, trace_id = tracer.explain(ASKED, choose)
    return answer, trace_id, tracer.finish()


def test_a_trace_has_the_question_the_articles_and_the_answer(stored_traces: Traces) -> None:
    server = FakeOllama((2, "Lỗ 5 tỷ."), (7, "words"), tokens=(812, 34))

    answer, trace_id, arrived = traced(server)

    assert answer == Answer((Reason(LATE.url, "Lỗ 5 tỷ."),), ("unknown source",))
    # Nothing waits here, so the command has waited
    [trace] = stored_traces()
    assert arrived == {trace.info.trace_id} == {trace_id}
    assert Tracer(PROMPT_FILE).experiment_id == trace.info.experiment_id
    root, search, ask = trace.data.spans
    assert [(span.name, span.span_type) for span in (root, search, ask)] == [
        ("explain", "CHAIN"),
        ("search", "RETRIEVER"),
        ("ask", "CHAT_MODEL"),
    ]
    assert root.parent_id is None
    assert search.parent_id == ask.parent_id == root.span_id
    assert root.inputs == {
        "symbol": "XFLY",
        "session": "2027-03-10",
        "move": -6.2,
        "median": -0.3,
        "down": 18,
        "of": 33,
    }
    assert root.outputs == {
        "reasons": [{"url": LATE.url, "quote": "Lỗ 5 tỷ."}],
        "corrections": ["unknown source"],
    }
    assert search.inputs == {"articles": 2}
    assert search.outputs == [
        {
            "number": 1,
            "url": EARLY.url,
            "title": "Giá dầu tăng",
            "published_at": "2027-03-10T08:00:00+07:00",
        },
        {
            "number": 2,
            "url": LATE.url,
            "title": "Biển Xanh lỗ",
            "published_at": "2027-03-10T16:00:00+07:00",
        },
    ]
    assert ask.inputs == {"messages": [{"role": "user", "content": server.prompts[0]}]}
    # As the model said it, before the rules
    assert ask.outputs == {
        "choices": [{"article": 2, "quote": "Lỗ 5 tỷ."}, {"article": 7, "quote": "words"}]
    }
    assert ask.model_name == MODEL.name
    assert isinstance(ask.get_attribute("seconds"), float)
    usage = {"input_tokens": 812, "output_tokens": 34, "total_tokens": 846}
    assert ask.get_attribute("mlflow.chat.tokenUsage") == usage
    # MLflow adds them up only if they are where it expects them
    assert trace.info.token_usage == usage


def test_the_tags_of_a_trace(stored_traces: Traces, monkeypatch: pytest.MonkeyPatch) -> None:
    traced(FakeOllama((1, "Giá dầu tăng"), (7, "words")))
    monkeypatch.setenv("STOCK_PREDICTION_COMMIT", "abc123")
    traced(FakeOllama())

    first, second = (
        {name: text for name, text in trace.info.tags.items() if not name.startswith("mlflow.")}
        for trace in stored_traces()
    )

    prompt = hashlib.md5(PROMPT_FILE.read_bytes(), usedforsecurity=False).hexdigest()
    assert first == {
        "symbol": "XFLY",
        "session": "2027-03-10",
        "model": "made-up:1b",
        "model_digest": "a" * 12,
        "prompt": prompt[:12],
        "reason": "yes",
        "corrections": "1",
    }
    assert second == {**first, "commit": "abc123", "reason": "no", "corrections": "0"}


def test_a_server_that_does_not_count_tokens(stored_traces: Traces) -> None:
    answer, _, arrived = traced(FakeOllama((1, "Giá dầu tăng")))

    assert len(answer.reasons) == len(arrived) == 1
    [trace] = stored_traces()
    assert trace.data.spans[2].get_attribute("mlflow.chat.tokenUsage") is None


def test_an_answer_that_cannot_be_used_has_a_trace(stored_traces: Traces) -> None:
    answer = said("Not JSON", prompt_eval_count=812, eval_count=34)
    server = FakeOllama(broken={"/api/chat": answer})
    tracer = Tracer(PROMPT_FILE)
    choose = LanguageModel(SETTINGS, PROMPT, server.ollama(), tracer)

    with pytest.raises(ModelError, match="did not write JSON"):
        tracer.explain(ASKED, choose)

    assert len(tracer.finish()) == 1
    [trace] = stored_traces()
    ask = trace.data.spans[2]
    assert trace.info.state == "ERROR"
    assert ask.inputs["messages"][0]["content"] == server.prompts[0]
    assert trace.info.token_usage == {
        "input_tokens": 812,
        "output_tokens": 34,
        "total_tokens": 846,
    }
    assert "reason" not in trace.info.tags


def test_a_question_without_articles_has_only_the_root(stored_traces: Traces) -> None:
    tracer = Tracer(PROMPT_FILE)
    choose = LanguageModel(SETTINGS, PROMPT, FakeOllama().ollama(), tracer)

    tracer.explain(question(), choose)
    tracer.finish()

    [trace] = stored_traces()
    assert [span.name for span in trace.data.spans] == ["explain"]


@pytest.mark.usefixtures("mlflow_store")
def test_mlflow_that_is_away_costs_only_the_trace(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", AWAY)

    answer, trace_id, arrived = traced(FakeOllama((2, "Lỗ 5 tỷ.")))

    assert answer.reasons == (Reason(LATE.url, "Lỗ 5 tỷ."),)
    assert (trace_id, arrived) == (None, frozenset())
    [warning] = caplog.messages
    assert warning.startswith("no traces, because MLflow cannot be used: ")


@pytest.mark.usefixtures("mlflow_store")
def test_mlflow_that_goes_away_costs_only_the_trace(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise mlflow.MlflowException("the request was: Biển Xanh lỗ")

    monkeypatch.setattr("mlflow.tracing.client.TracingClient.start_trace", refuse)
    monkeypatch.setattr("mlflow.tracing.client.TracingClient.log_spans", refuse)

    answer, _, arrived = traced(FakeOllama((2, "Lỗ 5 tỷ.")))

    assert len(answer.reasons) == 1
    assert arrived == frozenset()
    assert "1 of 1 traces did not reach MLflow" in caplog.messages
    # MLflow writes to stderr on its own
    assert "Biển Xanh" not in caplog.text + "".join(capfd.readouterr())


@pytest.mark.usefixtures("mlflow_store")
def test_a_server_that_is_gone_at_the_end_is_asked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def gone(_: object, trace_id: str, **__: object) -> None:
        asked.append(trace_id)
        raise mlflow.MlflowException("no connection")

    tracer = Tracer(PROMPT_FILE)
    choose = LanguageModel(SETTINGS, PROMPT, FakeOllama().ollama(), tracer)
    for _ in range(3):
        tracer.explain(ASKED, choose)
    monkeypatch.setattr(mlflow.MlflowClient, "get_trace", gone)

    assert tracer.finish() == frozenset()
    assert len(asked) == 1


def test_the_model_answers_the_same_without_a_tracer() -> None:
    server = FakeOllama((2, "Lỗ 5 tỷ."))

    answer = explain(ASKED, LanguageModel(SETTINGS, PROMPT, server.ollama()))

    assert answer == Answer((Reason(LATE.url, "Lỗ 5 tỷ."),))


def test_why_with_a_trace(
    stored: Path,
    stored_traces: Traces,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve(FakeOllama((1, "its LARGEST customer")), monkeypatch)

    command.main(["why", "AAA"])
    without = capsys.readouterr().out
    assert stored_traces() == []
    command.main(["why", "AAA", "--trace"])

    assert capsys.readouterr().out == without
    [trace] = stored_traces()
    assert trace.info.tags["symbol"] == "AAA"
    assert trace.info.tags["reason"] == "yes"


def test_why_keeps_the_trace_of_a_failure(
    stored: Path,
    stored_traces: Traces,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve(FakeOllama(broken={"/api/chat": said("Not JSON")}), monkeypatch)

    assert "did not write JSON" in failure(capsys, "why", "AAA", "--trace")

    assert len(stored_traces()) == 1


@pytest.mark.usefixtures("mlflow_store")
def test_why_answers_when_mlflow_is_away(
    stored: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    serve(FakeOllama((1, "its LARGEST customer")), monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", AWAY)
    caplog.set_level(logging.WARNING)

    command.main(["why", "AAA", "--trace"])

    assert '- "its LARGEST customer"' in capsys.readouterr().out
    assert "no traces" in caplog.text


def test_only_a_trace_needs_mlflow(stored: Path) -> None:
    """In a process of its own, because the tests have imported it."""
    script = """
import json, sys
from stock_prediction.moves import command
command.main(["grade", "--by", "newest"])
from stock_prediction.moves import explain, grade, model, why
print(json.dumps(sorted(name for name in sys.modules if name.split(".")[0] == "mlflow")))
"""

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], cwd=stored, capture_output=True, text=True, check=True
    )

    *grades, imported = done.stdout.splitlines()
    assert grades[-1].startswith("total")
    assert json.loads(imported) == []
