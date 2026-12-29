import math
from collections.abc import Callable
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow.models import infer_signature

from stock_prediction import registry
from stock_prediction.evaluation import HOLDOUT_START, score, walk_forward
from stock_prediction.features import FEATURES
from stock_prediction.gate import Check, run_gate
from stock_prediction.models import HistoricalMean, LinearModel, Model
from tests.conftest import SIGNAL, noise, random_features

# Starts half a year before the first fold, so that the baselines have something to learn from
DAYS = pd.bdate_range("2024-07-01", "2026-02-27")
CHECKS = [
    "beats baseline",
    "keeps up with champion",
    "as new as champion",
    "traceable",
    "right columns",
    "remembers",
    "possible predictions",
]
COMMIT = "mlflow.source.git.commit"


@pytest.fixture
def data() -> pd.DataFrame:
    frame = random_features(list("ABCDE"), DAYS)
    frame["target"] = 0.01 * frame[SIGNAL] + noise(len(frame))
    return frame


@pytest.fixture(autouse=True)
def code_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty MLflow store, and version tags that do not depend on the real repository."""
    monkeypatch.chdir(tmp_path)
    tags = {"git_dirty": "false", COMMIT: "0123456789abcdef"}
    monkeypatch.setattr(registry, "version_tags", lambda files: tags)


def register(data: pd.DataFrame) -> int:
    return registry.train_and_register(data, [], "ridge", LinearModel)


def gate(version: int, data: pd.DataFrame) -> dict[str, Check]:
    checks = run_gate(version, data.drop(columns="target"), data)
    assert [check.name for check in checks] == CHECKS
    return {check.name: check for check in checks}


def rank_ic(data: pd.DataFrame, make_model: Callable[[], Model]) -> str:
    """The walk-forward score as the gate prints it, computed here instead of read from a run."""
    predictions = walk_forward(data, {"model": make_model})
    return f"{score(predictions, ['model'])['rank_ic'].item():.4f}"


def failed(checks: dict[str, Check]) -> list[str]:
    return [name for name, check in checks.items() if not check.passed]


def run_tags(version: int) -> tuple[str, dict[str, str]]:
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(registry.MODEL_NAME, str(version)).run_id
    assert run_id is not None
    return run_id, client.get_run(run_id).data.tags


def verdict(version: int) -> tuple[str | None, str | None]:
    tags = mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, str(version)).tags
    return tags.get(registry.GATE_TAG), tags.get("gate_failed")


def test_a_healthy_version_passes_with_and_without_a_champion(data: pd.DataFrame) -> None:
    checks = gate(register(data), data)

    assert failed(checks) == []
    assert checks["keeps up with champion"].detail == "no champion yet"
    assert checks["traceable"].detail == "commit 0123456, git_dirty false"
    assert verdict(1) == ("passed", None)
    assert registry.promote(1) is None

    checks = gate(register(data), data)

    assert failed(checks) == []
    expected = f"version 1 has {rank_ic(data, LinearModel)}"
    assert checks["keeps up with champion"].detail.endswith(expected)
    assert registry.promote(2) == 1


def symbol_drift(data: pd.DataFrame) -> pd.DataFrame:
    """The symbol says more about the return than the features do, which only the baseline uses."""
    drift = data["symbol"].map({"A": 0.01, "B": 0.005, "C": 0.0, "D": -0.005, "E": -0.01})
    return data.assign(target=drift + 0.002 * data[SIGNAL] + noise(len(data)))


def wrong_after_test_period(data: pd.DataFrame) -> pd.DataFrame:
    """Same walk-forward score, but the registered model learns the opposite from newer rows."""
    changed = data.copy()
    newest = changed["date"] >= HOLDOUT_START
    changed.loc[newest, "target"] = -0.2 * changed.loc[newest, SIGNAL]
    return changed


# {baseline} and {champion} stand for scores that the test computes
CASES: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame], str, bool]] = [
    # with a champion its much better score would fail the version too
    ("beats baseline", symbol_drift, "baseline {baseline}", False),
    (
        "keeps up with champion",
        lambda data: data.assign(target=data["target"] - 0.003 * data[SIGNAL]),
        "version 1 has {champion}",
        True,
    ),
    (
        "keeps up with champion",
        lambda data: data[data["date"] >= "2025-01-01"],
        "the scores are not comparable",
        True,
    ),
    (
        "as new as champion",
        lambda data: data[data["date"] < "2026-01-15"],
        "until 2026-02-27",
        True,
    ),
    ("remembers", wrong_after_test_period, "it has learned, needs {champion}", True),
    (
        "possible predictions",
        lambda data: data.assign(target=100 * data["target"]),
        "limit is 40.3%",
        True,
    ),
]


@pytest.mark.parametrize(("check", "change", "detail", "with_champion"), CASES)
def test_one_cause_fails_one_check(
    data: pd.DataFrame,
    check: str,
    change: Callable[[pd.DataFrame], pd.DataFrame],
    detail: str,
    with_champion: bool,
) -> None:
    gate(register(data), data)
    if with_champion:
        registry.promote(1)
    changed = change(data)

    checks = gate(register(changed), changed)

    assert failed(checks) == [check]
    expected = detail.format(
        baseline=rank_ic(changed, HistoricalMean), champion=rank_ic(data, LinearModel)
    )
    assert expected in checks[check].detail
    assert verdict(2) == ("failed", check)
    with pytest.raises(registry.GateNotPassedError, match="stock-prediction gate --version 2"):
        registry.promote(2)


def test_a_model_with_other_columns_is_not_used(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "FEATURES", FEATURES[::-1])

    checks = gate(register(data), data)

    assert failed(checks) == ["right columns", "remembers", "possible predictions"]
    assert checks["right columns"].detail == "the features in another order"
    assert checks["possible predictions"].detail == "not run: wrong columns"


def test_missing_or_nan_values_fail_their_checks(data: pd.DataFrame) -> None:
    gate(register(data), data)
    registry.promote(1)
    model = LinearModel()
    model.fit(data, data["target"])
    example = data[list(FEATURES)].head()
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            model.pipeline,
            name="model",
            signature=infer_signature(example, model.predict(data.head())),
            pip_requirements=["scikit-learn"],
            registered_model_name=registry.MODEL_NAME,
        )

    checks = gate(2, data)

    assert failed(checks) == [
        "beats baseline",
        "keeps up with champion",
        "as new as champion",
        "traceable",
        "remembers",
    ]

    run_id, _ = run_tags(1)
    mlflow.MlflowClient().log_metric(run_id, "rank_ic", math.nan)

    # the champion is compared with itself
    checks = gate(1, data)

    assert failed(checks) == ["beats baseline", "keeps up with champion", "remembers"]


class BrokenByNewData(LinearModel):
    """Scores as usual, but the model fitted on the newest rows predicts NaN."""

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        super().fit(features, target)
        if features["date"].max() >= HOLDOUT_START:
            self.pipeline[-1].intercept_ = math.nan


def test_nan_predictions_fail(data: pd.DataFrame) -> None:
    version = registry.train_and_register(data, [], "ridge", BrokenByNewData)

    assert failed(gate(version, data)) == ["remembers", "possible predictions"]


def test_only_the_latest_verdict_counts(data: pd.DataFrame) -> None:
    version = register(data)
    with pytest.raises(registry.GateNotPassedError, match="has not passed the gate"):
        registry.promote(version)
    run_id, tags = run_tags(version)
    client = mlflow.MlflowClient()
    client.delete_tag(run_id, COMMIT)

    checks = gate(version, data)

    assert failed(checks) == ["traceable"]
    assert checks["traceable"].detail == "commit missing, git_dirty false"
    assert verdict(version) == ("failed", "traceable")
    with pytest.raises(registry.GateNotPassedError):
        registry.promote(version)
    assert registry.promote(version, skip_gate=True) is None

    client.set_tag(run_id, COMMIT, tags[COMMIT])

    client.set_tag(run_id, "git_dirty", "true")
    assert failed(gate(version, data)) == ["traceable"]
    client.set_tag(run_id, "git_dirty", "false")

    assert failed(gate(version, data)) == []
    assert verdict(version) == ("passed", None)
    assert registry.promote(version) == version
    with pytest.raises(mlflow.MlflowException):
        registry.promote(version + 1)
