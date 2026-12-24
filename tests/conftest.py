from pathlib import Path

import pytest

PARAMS = """\
# Hyperparameters, written by `stock-prediction tune`
ridge:
  alpha: 1.0
lightgbm:
  n_estimators: 10
  learning_rate: 0.1
  num_leaves: 4
"""


@pytest.fixture(autouse=True)
def no_mlflow_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this, tests write their runs and models to the server that the shell points to."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)


@pytest.fixture
def params_file(tmp_path: Path) -> Path:
    """A params.yaml with few and small trees, so that the tests stay fast."""
    path = tmp_path / "params.yaml"
    path.write_text(PARAMS, encoding="utf-8")
    return path
