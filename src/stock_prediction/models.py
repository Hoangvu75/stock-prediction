"""Models that predict the target from the features, all behind one interface."""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stock_prediction.features import FEATURES


class Model(Protocol):
    """`features` always has the columns symbol, date, *FEATURES."""

    params: Mapping[str, float]

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None: ...

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]: ...


class ZeroReturn:
    """The price stays where it is."""

    params: Mapping[str, float] = {}

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        pass

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        return np.zeros(len(features))


class HistoricalMean:
    """Mean training target of the symbol, or of all symbols for one not seen in training."""

    params: Mapping[str, float] = {}

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        self.means = target.groupby(features["symbol"].to_numpy()).mean()
        self.overall = float(target.mean())

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        means = features["symbol"].map(self.means).fillna(self.overall)
        return means.to_numpy(dtype="float64")


class LinearModel:
    """Ridge regression on standardised features."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.params: Mapping[str, float] = {"alpha": alpha}
        self.pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        self.pipeline.fit(features[list(FEATURES)], target)

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        return np.asarray(self.pipeline.predict(features[list(FEATURES)]), dtype="float64")


class LightGbmModel:
    """Gradient-boosted trees, which can learn thresholds and interactions that Ridge cannot."""

    def __init__(self, **params: float) -> None:
        self.params: Mapping[str, float] = params
        # Deterministic, so that a tuning result or a registered version can be reproduced
        self.regressor = LGBMRegressor(
            random_state=0, deterministic=True, force_row_wise=True, verbose=-1
        ).set_params(**params)

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        self.regressor.fit(features[list(FEATURES)], target)

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        return np.asarray(self.regressor.predict(features[list(FEATURES)]), dtype="float64")


def load_models(path: Path) -> dict[str, Callable[[], Model]]:
    """The models to compare, with the hyperparameters that `stock-prediction tune` chose."""
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        "zero": ZeroReturn,
        "historical_mean": HistoricalMean,
        "ridge": partial(LinearModel, **params["ridge"]),
        "lightgbm": partial(LightGbmModel, **params["lightgbm"]),
    }
