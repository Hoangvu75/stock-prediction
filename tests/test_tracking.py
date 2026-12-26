from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from stock_prediction.evaluation import score
from stock_prediction.models import load_models
from stock_prediction.tracking import EXPERIMENT, image_commit, log_evaluation, version_tags


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Two folds of 10 sessions and 4 symbols for the zero and the ridge model."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2018-06-18", periods=20)
    rows = pd.MultiIndex.from_product([days, ["AAA", "BBB", "CCC", "DDD"]]).to_frame(
        index=False, name=["date", "symbol"]
    )
    rows["fold"] = np.where(rows["date"] < "2018-07-01", "2018H1", "2018H2")
    rows["target"] = rng.normal(0, 0.03, len(rows))
    return pd.concat(
        [
            rows.assign(model="zero", prediction=0.0),
            rows.assign(model="ridge", prediction=rng.normal(0, 0.01, len(rows))),
        ],
        ignore_index=True,
    )


def test_one_run_per_model_with_params_scores_and_versions(
    predictions: pd.DataFrame, tmp_path: Path, params_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # MLflow's default store is in the working directory
    data = tmp_path / "features.parquet"
    data.write_bytes(b"hello")
    models = {name: load_models(params_file)[name] for name in ("zero", "ridge")}

    log_evaluation(predictions, models, [data])

    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    runs = {run.info.run_name: run for run in client.search_runs([experiment.experiment_id])}
    assert set(runs) == {"zero", "ridge"}
    ridge = runs["ridge"]
    assert ridge.data.params["alpha"] == "1.0"
    assert ridge.data.params["first_test"] == str(predictions["date"].min().date())
    assert ridge.data.params["last_test"] == str(predictions["date"].max().date())
    expected = score(predictions, ["model"]).set_index("model").loc["ridge"]
    for metric in ("mae", "direction", "rank_ic"):
        assert ridge.data.metrics[metric] == pytest.approx(expected[metric])
    folds = score(predictions[predictions["model"] == "ridge"], ["fold"])
    history = client.get_metric_history(ridge.info.run_id, "fold_rank_ic")
    assert [point.step for point in history] == [0, 1]
    assert [point.value for point in history] == pytest.approx(folds["rank_ic"].tolist())
    table = mlflow.artifacts.load_text(f"{ridge.info.artifact_uri}/folds.csv")
    assert table.splitlines()[0] == "fold,mae,direction,rank_ic"
    assert ridge.data.tags["features_md5"] == "5d41402abc4b2a76b9719d911017c592"
    assert ridge.data.tags["git_dirty"] in {"true", "false"}
    # always predicting 0 gives no direction, and a ranking worth 0
    zero = runs["zero"].data.metrics
    assert set(zero) == {"mae", "rank_ic", "fold_rank_ic"}
    assert zero["rank_ic"] == 0


def test_version_changes_with_any_single_value(tmp_path: Path) -> None:
    file = tmp_path / "features.parquet"
    values = np.arange(20_000.0)
    pd.DataFrame({"ret_1": values}).to_parquet(file)
    before = version_tags([file])
    pd.DataFrame({"ret_1": values}).to_parquet(file)
    again = version_tags([file])
    values[15_000] += 1e-9
    pd.DataFrame({"ret_1": values}).to_parquet(file)

    assert again == before
    assert version_tags([file])["features_md5"] != before["features_md5"]


def test_the_image_says_which_commit_it_was_built_from(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOCK_PREDICTION_COMMIT", "0123456")

    assert image_commit() == "0123456"
    assert version_tags([]) == {"git_dirty": "false", "mlflow.source.git.commit": "0123456"}


def test_without_an_image_there_is_no_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STOCK_PREDICTION_COMMIT", raising=False)

    assert image_commit() is None
