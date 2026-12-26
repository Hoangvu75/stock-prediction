"""Wait until a version answers, then check that it serves the same numbers as offline."""

import logging
import statistics
from collections.abc import Hashable, Mapping
from time import monotonic, perf_counter, sleep
from typing import Any

import httpx
import pandas as pd

from stock_prediction.api import usable
from stock_prediction.registry import MODEL_NAME, predict_with

logger = logging.getLogger(__name__)

# While pods are replaced, the old version and the new one answer in turn
_IN_A_ROW = 5


class NotServedError(Exception):
    """The model server did not answer with this version in time."""


class SmokeTestError(Exception):
    """The served model does not match the registered one."""


def _named(version: object, commit: object) -> str:
    return f"version {version} of commit {str(commit)[:7]}" if commit else f"version {version}"


def _served(model: httpx.Client) -> tuple[object, object] | str:
    try:
        response = model.get(f"/v1/models/{MODEL_NAME}")
        response.raise_for_status()
        body = response.json()
        return body["version"], body.get("commit")
    except httpx.HTTPStatusError as error:
        return f"status {error.response.status_code}"
    except (httpx.RequestError, ValueError, KeyError, TypeError) as error:
        return f"no answer ({type(error).__name__})"


def wait_until_served(
    model: httpx.Client,
    version: int,
    timeout: float,
    pause: float = 1,
    *,
    commit: str | None = None,
) -> None:
    """Wait for this version and, if a commit is given, for the image that was built from it."""
    deadline = monotonic() + timeout
    streak = 0
    while True:
        seen = _served(model)
        right = (
            not isinstance(seen, str)
            and seen[0] == version
            and (commit is None or seen[1] == commit)
        )
        streak = streak + 1 if right else 0
        if streak == _IN_A_ROW:
            return
        if monotonic() >= deadline:
            raise NotServedError(
                f"{_named(version, commit)} is not served after {timeout:g} s, "
                f"last seen: {seen if isinstance(seen, str) else _named(*seen)}"
            )
        sleep(pause)


def _ask(model: httpx.Client, version: int, row: Mapping[Hashable, Any]) -> float:
    symbol = row["symbol"]
    features = {name: value for name, value in row.items() if name not in {"symbol", "date"}}
    try:
        response = model.post(f"/v1/models/{MODEL_NAME}:predict", json={"instances": [features]})
    except httpx.RequestError as error:
        raise SmokeTestError(f"{symbol}: no answer ({type(error).__name__})") from error
    if response.status_code != 200:
        raise SmokeTestError(
            f"{symbol}: the server refused the features: "
            f"{response.status_code} {response.text[:300]}"
        )
    answer = usable(response.json())
    if answer is None:
        raise SmokeTestError(f"{symbol}: unusable answer: {response.text[:300]}")
    prediction, answered = answer
    if answered != version:
        raise SmokeTestError(f"{symbol}: version {answered} answered, not version {version}")
    return prediction


def compare(model: httpx.Client, version: int, features: pd.DataFrame) -> None:
    """Ask the server one symbol at a time, as the API does, and compare with the model itself."""
    if features.empty:
        raise SmokeTestError("no symbol to compare")
    served: list[float] = []
    waited: list[float] = []
    # The server first: when the features do not fit the model, its error names them
    for row in features.to_dict("records"):
        started = perf_counter()
        served.append(_ask(model, version, row))
        waited.append(perf_counter() - started)
    offline = predict_with(version, features)["prediction"]
    # Equal to the last bit, because the model, the features and the libraries are the same
    differ = [
        f"{symbol} served {a} offline {b}"
        for symbol, a, b in zip(features["symbol"], served, offline, strict=True)
        if a != b
    ]
    if differ:
        raise SmokeTestError(
            f"{len(differ)} of {len(served)} symbols differ: {', '.join(differ[:5])}"
        )
    logger.info(
        "%d symbols are the same, median %.0f ms per request",
        len(served),
        statistics.median(waited) * 1000,
    )
