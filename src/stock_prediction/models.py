"""Models that predict the target from the features, all behind one interface."""

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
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


BASELINES: dict[str, Callable[[], Model]] = {
    "zero": ZeroReturn,
    "historical_mean": HistoricalMean,
    "ridge": LinearModel,
}
