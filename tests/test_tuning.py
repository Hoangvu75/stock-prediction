from collections.abc import Mapping
from pathlib import Path

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from mlflow.entities import Run

from stock_prediction import tuning
from stock_prediction.evaluation import FIRST_TEST
from stock_prediction.features import FEATURES
from stock_prediction.target import HORIZON

# Four tuning folds, 2020H1 to 2021H2, and the first months of the test period
DAYS = pd.bdate_range("2019-07-01", "2022-06-30")


@pytest.fixture(autouse=True)
def empty_mlflow_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    index = pd.MultiIndex.from_product([symbols, DAYS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    frame = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    frame["target"] = 0.02 * frame["ret_5"] + rng.normal(0, 0.03, len(frame))
    return frame


class FollowsRet5:
    """Predicts the target well with a positive sign and badly with a negative one."""

    def __init__(self, sign: float) -> None:
        self.params: Mapping[str, float] = {"sign": sign}

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        pass

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        return np.asarray(self.params["sign"] * features["ret_5"], dtype="float64")


def logged_runs() -> tuple[Run, list[Run]]:
    """The parent run, and its trials in the order they ran."""
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(tuning.EXPERIMENT)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    (parent,) = [run for run in runs if "mlflow.parentRunId" not in run.data.tags]
    children = [
        run for run in runs if run.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    ]
    assert len(children) == len(runs) - 1
    return parent, sorted(children, key=lambda run: str(run.info.run_name))


@pytest.mark.parametrize("name", tuning.SPACES)
def test_the_test_period_does_not_influence_any_trial(
    data: pd.DataFrame, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(1)
    changed = data.copy()
    # a target belongs to the test period as soon as it ends there
    first_late_target = DAYS[DAYS < FIRST_TEST][-HORIZON]
    late_target = changed["date"] >= first_late_target
    changed.loc[late_target, "target"] = rng.normal(5, 1, late_target.sum())
    late = changed["date"] >= FIRST_TEST
    changed.loc[late, list(FEATURES)] = rng.normal(5, 1, (late.sum(), len(FEATURES)))

    chosen, trials = [], []
    for experiment, frame in {"original": data, "changed": changed}.items():
        monkeypatch.setattr(tuning, "EXPERIMENT", experiment)
        chosen.append(tuning.tune(frame, name, trials=3, tags={}))
        trials.append([run.data.metrics["rank_ic"] for run in logged_runs()[1]])

    assert chosen[0] == chosen[1]
    # the choice alone can stay the same by luck
    assert len(trials[0]) == 3
    assert trials[0] == trials[1]


def test_the_best_trial_wins_and_every_trial_is_recorded(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Trial 10 is the first one the pruner may stop, and the only bad one
    monkeypatch.setitem(
        tuning.SPACES,
        "stub",
        lambda trial: FollowsRet5(
            trial.suggest_float("sign", -1.0, -0.5)
            if trial.number == 10
            else trial.suggest_float("sign", 0.5, 1.0)
        ),
    )

    best = tuning.tune(data, "stub", trials=11, tags={"features_md5": "abc"})

    parent, children = logged_runs()
    assert parent.info.run_name == "stub"
    assert parent.data.tags["features_md5"] == "abc"
    assert parent.data.params == {
        "model": "stub",
        "trials": "11",
        "first_tuning": "2020-01-01",
        "last_tuning": str(DAYS[DAYS < FIRST_TEST][-HORIZON - 1].date()),
        "sign": str(best["sign"]),
    }
    assert best["sign"] > 0
    assert [run.info.run_name for run in children] == [f"trial-{n:03d}" for n in range(11)]
    assert {run.info.status for run in children} == {"FINISHED"}
    assert [run.data.tags["state"] for run in children] == ["complete"] * 10 + ["pruned"]
    history = [
        len(mlflow.MlflowClient().get_metric_history(run.info.run_id, "rank_ic"))
        for run in children
    ]
    assert history == [4] * 10 + [3]
    finals = [run.data.metrics["rank_ic"] for run in children]
    assert parent.data.metrics["best_rank_ic"] == max(finals) > 0.3
    assert finals[10] < -0.3
