"""The model registry: numbered model versions, and an alias for the version in use."""

from collections.abc import Callable, Sequence
from datetime import datetime
from importlib.metadata import version as installed_version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow.models import ModelSignature, infer_signature

from stock_prediction.data.sources import VN_TZ
from stock_prediction.evaluation import walk_forward
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel, LinearModel, Model
from stock_prediction.tracking import image_commit, log_scores, version_tags

EXPERIMENT = "training"
MODEL_NAME = "vn30-return-5d"
CHAMPION = "champion"
# When a version became the champion, once for every time. MLflow keeps no history of an alias.
SINCE_TAG = "champion_since"
GATE_TAG = "gate"
GATE_PASSED = "passed"
STAGING_TAG = "staging"
REFERENCE = "reference.parquet"


class UncommittedCodeError(Exception):
    """The running code differs from its commit, so the model could not be rebuilt from Git."""


class NoChampionError(Exception):
    """No version was the champion at that time."""


class GateNotPassedError(Exception):
    """The version has not passed the gate, so it may not become the champion."""


class StagingNotPassedError(Exception):
    """The version has not passed in staging, so it may not go to production."""


class NoReferenceError(Exception):
    """The run of this version has no copy of the data it learned from."""


class MissingFeaturesError(Exception):
    """The features do not have a column that this version needs."""


def _requirements(*packages: str) -> list[str]:
    # Listed by hand: MLflow's own detection takes 10 seconds and also picks up pytest
    return [
        f"{package}=={installed_version(package)}"
        for package in ("mlflow", "numpy", "pandas", *packages)
    ]


def _register(model: Model, signature: ModelSignature) -> int:
    """Log a fitted model in its own MLflow flavour, as a new version of the registered model."""
    if isinstance(model, LightGbmModel):
        # The Booster, not the scikit-learn wrapper: MLflow stores it in LightGBM's own text
        # format instead of a pickle
        info = mlflow.lightgbm.log_model(
            model.regressor.booster_,
            name="model",
            signature=signature,
            pip_requirements=_requirements("lightgbm"),
            registered_model_name=MODEL_NAME,
        )
    elif isinstance(model, LinearModel):
        info = mlflow.sklearn.log_model(
            model.pipeline,
            name="model",
            signature=signature,
            pip_requirements=_requirements("scikit-learn", "skops"),
            registered_model_name=MODEL_NAME,
        )
    else:
        raise TypeError(f"{type(model).__name__} has no MLflow flavour")
    return int(info.registered_model_version)


def train_and_register(
    data: pd.DataFrame, files: list[Path], name: str, make_model: Callable[[], Model]
) -> int:
    """Score this way of training on the test period, then fit on every row and register that model.

    The score belongs to the recipe, not to the registered model: that one has also learned from the
    test period and the holdout, so no session is left that could score it fairly.
    """
    tags = version_tags(files)
    if tags["git_dirty"] == "true":
        raise UncommittedCodeError(
            "the code has uncommitted changes, so this model could not be rebuilt from Git; "
            "commit them first"
        )
    predictions = walk_forward(data, {name: make_model})
    model = make_model()
    model.fit(data, data["target"])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name, tags=tags):
        log_scores(name, model.params, predictions)
        mlflow.log_params(
            {"train_start": data["date"].min().date(), "train_end": data["date"].max().date()}
        )
        _log_reference(data)
        # With a signature the model rejects input with missing columns or wrong types
        example = data.head()
        return _register(model, infer_signature(example[list(FEATURES)], model.predict(example)))


def _log_reference(data: pd.DataFrame) -> None:
    """Keep the features, so that later sessions can be compared with them."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / REFERENCE
        data.loc[:, ["symbol", "date", *FEATURES]].to_parquet(path, index=False)
        mlflow.log_artifact(str(path))


def set_staging(version: int, verdict: str) -> None:
    mlflow.MlflowClient().set_model_version_tag(MODEL_NAME, str(version), STAGING_TAG, verdict)


def pass_staging(version: int) -> None:
    """Record that this version passed, and that this image did too."""
    set_staging(version, GATE_PASSED)
    # A later version of the same image does not have to pass again
    if commit := image_commit():
        mlflow.MlflowClient().set_registered_model_tag(
            MODEL_NAME, f"staging_{commit[:12]}", GATE_PASSED
        )


def check_gate(version: int) -> None:
    tags = mlflow.MlflowClient().get_model_version(MODEL_NAME, str(version)).tags
    verdict = tags.get(GATE_TAG)
    if verdict != GATE_PASSED:
        raise GateNotPassedError(
            f"version {version} has not passed the gate (verdict: {verdict or 'not checked'}); "
            f"see `stock-prediction gate --version {version}`"
        )


def check_image_staging() -> None:
    """Refuse an image that no version has passed with in staging."""
    commit = image_commit()
    # Without a commit this is a check by hand, outside an image
    if commit is None:
        return
    tags = mlflow.MlflowClient().get_registered_model(MODEL_NAME).tags
    if tags.get(f"staging_{commit[:12]}") != GATE_PASSED:
        raise StagingNotPassedError(
            f"this image (commit {commit[:7]}) has not passed in staging yet"
        )


def check_staging(version: int) -> None:
    check_gate(version)
    tags = mlflow.MlflowClient().get_model_version(MODEL_NAME, str(version)).tags
    staging = tags.get(STAGING_TAG)
    if staging != GATE_PASSED:
        raise StagingNotPassedError(
            f"version {version} has not passed in staging (verdict: {staging or 'not checked'}); "
            "set it in apps/model/environments/staging.yaml of stock-prediction-gitops first"
        )
    check_image_staging()


def champion_or_none() -> int | None:
    """Which version has the champion alias, or None."""
    alias = mlflow.MlflowClient().get_registered_model(MODEL_NAME).aliases.get(CHAMPION)
    # A number from a local store, but text from a server
    return None if alias is None else int(alias)


def promote(version: int, *, skip_gate: bool = False) -> int | None:
    """Make a version the champion and return the previous one, if there was one."""
    client = mlflow.MlflowClient()
    if not skip_gate:
        check_gate(version)
    tags = client.get_model_version(MODEL_NAME, str(version)).tags
    previous = champion_or_none()
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
    since = tags.get(SINCE_TAG, "")
    if previous != version or not since:
        times = [*since.split(), datetime.now(VN_TZ).isoformat(timespec="seconds")]
        client.set_model_version_tag(MODEL_NAME, str(version), SINCE_TAG, " ".join(times))
    return previous


def champion() -> int:
    return int(mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version)


def run_of(version: int) -> tuple[mlflow.MlflowClient, str]:
    client = mlflow.MlflowClient()
    run_id = client.get_model_version(MODEL_NAME, str(version)).run_id
    if run_id is None:
        raise ValueError(f"version {version} has no run")
    return client, run_id


def learned_until(version: int) -> pd.Timestamp:
    """The last session this version was trained on."""
    client, run_id = run_of(version)
    return pd.Timestamp(client.get_run(run_id).data.params["train_end"])


def learned_from(version: int) -> pd.DataFrame:
    """The features this version learned from, as they were when it was trained."""
    client, run_id = run_of(version)
    names = {artifact.path for artifact in client.list_artifacts(run_id)}
    if REFERENCE not in names:
        raise NoReferenceError(f"the run of version {version} has no {REFERENCE}")
    with TemporaryDirectory() as folder:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=REFERENCE, dst_path=folder
        )
        return pd.read_parquet(path)


def champion_at(moment: datetime) -> int:
    """The version that was the champion at a moment of the past.

    Today's champion may have learned from the sessions that a prediction for that moment is about.
    """
    promoted = [
        (since, int(version.version))
        for version in mlflow.search_model_versions(filter_string=f"name = '{MODEL_NAME}'")
        for since in map(datetime.fromisoformat, version.tags.get(SINCE_TAG, "").split())
        if since <= moment
    ]
    if not promoted:
        raise NoChampionError(f"no version was the champion at {moment:%Y-%m-%d %H:%M}")
    return max(promoted)[1]


def columns_for(version: int, features: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """The columns this version needs, in its order."""
    missing = [name for name in names if name not in features.columns]
    if missing:
        raise MissingFeaturesError(
            f"version {version} needs {', '.join(missing)}, which the features do not have"
        )
    return features.loc[:, list(names)]


def predict_with(version: int, features: pd.DataFrame) -> pd.DataFrame:
    """Predictions of a version, each with its number."""
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    names = model.metadata.get_input_schema().input_names()
    return features[["date", "symbol"]].assign(
        prediction=model.predict(columns_for(version, features, names)), model_version=version
    )
