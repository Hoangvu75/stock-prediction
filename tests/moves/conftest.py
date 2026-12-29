from collections.abc import Callable, Iterator
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow.entities import Trace
from mlflow.tracking import fluent

from tests.moves import BEFORE, SESSION, news_table, write_real, write_table, write_yaml
from tests.moves.fake_ollama import write_model_files


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with small files at the fixed paths, in which the command runs."""
    good = {"id": "good", "at": "2027-03-10 09:40", "title": "Secret", "summary": "XFLY secret"}
    shared = {
        "symbol": "XFLY",
        "move": -6.2,
        "market": {"median": -0.3, "down": 18, "of": 33},
        "news": [good],
    }
    write_yaml(
        tmp_path / "moves/invented.yaml",
        {
            "companies": {"XFLY": {"name": "Biển Xanh", "business": "hàng không"}},
            "session": SESSION,
            "previous_session": BEFORE,
            "questions": [
                {"id": "with-ở", "kind": "cause", "right": ["good"], **shared},
                {"id": "without", "kind": "noise", "right": [], **shared},
            ],
        },
    )
    write_real(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def stored(repository: Path) -> Path:
    """The prices of two sessions and the news of the second one, at the default paths."""
    closes = {"AAA": (100.0, 95.0), "BBB": (100.0, 99.0), "CCC": (100.0, 100.0)}
    rows = [
        (pd.Timestamp(day), symbol, close)
        for symbol, of_symbol in closes.items()
        for day, close in zip((BEFORE, SESSION), of_symbol, strict=True)
    ]
    prices = pd.DataFrame(rows, columns=["date", "symbol", "close"])
    write_table(repository / "data/raw/prices_dnse.parquet", prices)
    write_table(repository / f"data/news/{SESSION}.parquet", news_table())
    write_model_files(repository)
    return repository


@pytest.fixture
def mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """An MLflow of its own for the traces of one test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")
    # MLflow keeps the experiment of the process in both; setenv only makes the undo complete
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "0")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID")
    # The exporter belongs to the server that was set when the process sent its first trace
    mlflow.tracing.reset()  # type: ignore[no-untyped-call]
    yield
    mlflow.flush_trace_async_logging(terminate=True)
    mlflow.tracing.reset()  # type: ignore[no-untyped-call]


@pytest.fixture
def stored_traces(mlflow_store: None) -> Callable[[], list[Trace]]:
    """What the store has when it is called, without waiting for more. The oldest comes first."""

    def traces() -> list[Trace]:
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("explain-moves")
        if experiment is None:
            return []
        found = client.search_traces(locations=[experiment.experiment_id])
        return sorted(found, key=lambda one: one.info.request_time)

    return traces
