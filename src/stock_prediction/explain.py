"""Why a version predicted what it did: by how much each feature moved each prediction.

The parts start from the average, what the model predicts without knowing any feature, and add up
to the prediction exactly.
"""

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from lightgbm import Booster

from stock_prediction.registry import MODEL_NAME, columns_for

# Rounding stays far below this; a larger gap means the parts are of another model
TOLERANCE = 1e-9

Parts = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _lightgbm(uri: str, values: pd.DataFrame) -> Parts:
    """The average and the features as columns, and the predictions."""
    booster = mlflow.lightgbm.load_model(uri)
    if not isinstance(booster, Booster):
        raise TypeError(f"{uri} is a {type(booster).__name__}, not a LightGBM Booster")
    raw = np.asarray(booster.predict(values, pred_contrib=True), dtype="float64")
    # LightGBM puts the average last
    parts = np.column_stack([raw[:, -1], raw[:, :-1]])
    return parts, np.asarray(booster.predict(values), dtype="float64")


def _ridge(uri: str, values: pd.DataFrame) -> Parts:
    """The average and the features as columns, and the predictions."""
    pipeline = mlflow.sklearn.load_model(uri)
    scaler, ridge = pipeline[0], pipeline[-1]
    effects = scaler.transform(values) * ridge.coef_
    average = np.full(len(values), float(ridge.intercept_))
    parts = np.column_stack([average, effects]).astype("float64")
    return parts, np.asarray(pipeline.predict(values), dtype="float64")


def contributions(version: int, features: pd.DataFrame) -> pd.DataFrame:
    """Columns average, one per feature and prediction, for each row of features."""
    uri = f"models:/{MODEL_NAME}/{version}"
    info = mlflow.models.get_model_info(uri)
    names = info.signature.inputs.input_names()
    values = columns_for(version, features, names)
    flavors = info.flavors
    if "lightgbm" in flavors:
        parts, prediction = _lightgbm(uri, values)
    elif "sklearn" in flavors:
        parts, prediction = _ridge(uri, values)
    else:
        raise TypeError(f"version {version} is neither LightGBM nor scikit-learn: {list(flavors)}")
    gap = np.abs(parts.sum(axis=1) - prediction)
    if gap.size and gap.max() > TOLERANCE:
        raise ValueError(
            f"the parts of version {version} miss its predictions by up to {gap.max():.3g}, "
            "so they explain another model"
        )
    shares = pd.DataFrame(parts, index=features.index, columns=["average", *names])
    return shares.assign(prediction=prediction)


def _percent(value: float) -> str:
    return f"{value:+.2%}"


def report(
    symbol: str, features: pd.DataFrame, shares: pd.DataFrame, version: int, top: int
) -> str:
    """One stock's prediction, part by part, next to the mean part of all stocks of the session.

    A part about as large for every stock moves them all and does not explain the rank.
    """
    found = features.index[features["symbol"] == symbol]
    if found.empty:
        raise ValueError(f"{symbol} is not among the stocks")
    row = found[0]
    stock, own, mean = features.loc[row], shares.loc[row], shares.mean()
    rank = int(shares["prediction"].rank(method="min", ascending=False)[row])
    names = [str(name) for name in shares.columns if name not in ("average", "prediction")]
    ordered = sorted(names, key=lambda name: abs(own[name]), reverse=True)
    shown, rest = ordered[:top], ordered[top:]

    lines = [
        ("", "value", "effect", "all stocks"),
        ("average", "", _percent(own["average"]), _percent(mean["average"])),
    ]
    lines += [
        (name, f"{float(stock[name]):.4g}", _percent(own[name]), _percent(mean[name]))
        for name in shown
    ]
    if rest:
        label = f"{len(rest)} other feature{'s' if len(rest) > 1 else ''}"
        lines.append((label, "", _percent(own[rest].sum()), _percent(mean[rest].sum())))
    lines.append(("prediction", "", _percent(own["prediction"]), _percent(mean["prediction"])))

    day = pd.Timestamp(stock["date"]).date()
    title = (
        f"{symbol} on {day}, version {version}: {_percent(own['prediction'])}, "
        f"rank {rank} of {len(features)}"
    )
    return "\n".join([title, "", *_align(lines)])


def _align(lines: list[tuple[str, str, str, str]]) -> list[str]:
    """Names to the left, numbers to the right."""
    name, value, effect, everyone = (
        max(len(cell) for cell in column) for column in zip(*lines, strict=True)
    )
    return [
        "   ".join([a.ljust(name), b.rjust(value), c.rjust(effect), d.rjust(everyone)])
        for a, b, c, d in lines
    ]
