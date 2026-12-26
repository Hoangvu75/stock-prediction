import logging
from collections.abc import Iterator
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_prediction import registry, rollout
from stock_prediction.features import FEATURES
from tests.conftest import DAYS, Rewrite, pass_gate, register_lightgbm, served

OTHER = 5


Answer = int | tuple[int, str | None] | Exception


def answering(versions: Iterator[Answer]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = next(versions)
        if isinstance(item, Exception):
            raise httpx.ConnectError("down", request=request) from item
        body: dict[str, object] = {"name": registry.MODEL_NAME, "ready": True}
        if isinstance(item, tuple):
            body["version"], body["commit"] = item
        else:
            body["version"] = item
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handle), base_url="http://model"), seen


def latest(data: pd.DataFrame) -> pd.DataFrame:
    return data.loc[data["date"] == DAYS[-1], ["symbol", "date", *FEATURES]].reset_index(drop=True)


def through(client: TestClient, transport: httpx.BaseTransport) -> httpx.Client:
    return httpx.Client(transport=transport, base_url=str(client.base_url))


@pytest.mark.usefixtures("code_state")
def test_compare_matches_the_registered_model(
    data: pd.DataFrame, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    version = register_lightgbm(data)
    pass_gate(version)
    features = latest(data)
    model = served(version, tmp_path / "model", registry.MODEL_NAME)

    rollout.compare(model, version, features)

    assert f"{len(features)} symbols are the same, median" in caplog.text
    assert "ms per request" in caplog.text


@pytest.mark.usefixtures("code_state")
def test_compare_fails_when_a_served_feature_differs(data: pd.DataFrame, tmp_path: Path) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    features = latest(data)
    inner = served(version, tmp_path / "model", registry.MODEL_NAME)

    def alter(row: dict[str, object]) -> dict[str, object]:
        # The tiny tree may ignore ret_60; ret_5 is in the training target
        return dict(row, ret_5=float(row["ret_5"]) + 1.0)  # type: ignore[arg-type]

    model = through(inner, Rewrite(inner._transport, rewrite=alter))
    offline = registry.predict_with(version, features).set_index("symbol")["prediction"]

    with pytest.raises(rollout.SmokeTestError, match="symbols differ") as error:
        rollout.compare(model, version, features)

    message = str(error.value)
    symbol = str(features["symbol"].iloc[0])
    assert symbol in message
    assert "served" in message
    assert "offline" in message
    assert str(float(offline.loc[symbol])) in message


@pytest.mark.usefixtures("code_state")
def test_compare_fails_when_the_server_refuses_a_feature(
    data: pd.DataFrame, tmp_path: Path
) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    inner = served(version, tmp_path / "model", registry.MODEL_NAME)

    def drop(row: dict[str, object]) -> dict[str, object]:
        row.pop("rsi_14")
        return row

    model = through(inner, Rewrite(inner._transport, rewrite=drop))

    with pytest.raises(rollout.SmokeTestError, match="rsi_14") as error:
        rollout.compare(model, version, latest(data))

    assert "422" in str(error.value)


@pytest.mark.usefixtures("code_state")
def test_compare_fails_when_another_version_answers(data: pd.DataFrame, tmp_path: Path) -> None:
    version = register_lightgbm(data)
    pass_gate(version)
    inner = served(version, tmp_path / "model", registry.MODEL_NAME)

    def other(_request: httpx.Request, response: httpx.Response) -> httpx.Response:
        if response.request.method != "POST":
            return response
        body = response.json()
        body["model_version"] = OTHER
        return httpx.Response(200, json=body)

    model = through(inner, Rewrite(inner._transport, change=other))

    with pytest.raises(rollout.SmokeTestError, match=f"version {OTHER}"):
        rollout.compare(model, version, latest(data))


def test_compare_refuses_an_empty_frame() -> None:
    model, _ = answering(iter(()))

    with pytest.raises(rollout.SmokeTestError, match="no symbol to compare"):
        rollout.compare(model, 1, pd.DataFrame(columns=["symbol", "date", *FEATURES]))


def test_wait_needs_five_answers_in_a_row(clock: list[float]) -> None:
    versions = iter([OTHER, 7, OTHER, 7, 7, 7, 7, 7])
    model, seen = answering(versions)

    rollout.wait_until_served(model, 7, timeout=30)

    assert len(seen) == 8
    assert clock[0] == 7


def test_wait_gives_up_with_the_last_version(clock: list[float]) -> None:
    model, seen = answering(iter([OTHER] * 20))

    with pytest.raises(rollout.NotServedError, match="version 5") as error:
        rollout.wait_until_served(model, 7, timeout=3)

    assert "version 7 is not served after 3 s, last seen: version 5" in str(error.value)
    assert clock[0] >= 3
    assert len(seen) >= 2


def test_wait_retries_after_connection_errors(clock: list[float]) -> None:
    errors = [httpx.ConnectError("down")] * 3
    failures: list[int | Exception] = [*errors, 7, 7, 7, 7, 7]
    model, seen = answering(iter(failures))

    rollout.wait_until_served(model, 7, timeout=30)

    assert len(seen) == 8
    assert clock[0] == 7


def test_wait_respects_the_time_limit(clock: list[float]) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    model = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://model")

    with pytest.raises(rollout.NotServedError, match=r"no answer \(ConnectError\)"):
        rollout.wait_until_served(model, 7, timeout=2.5, pause=1)

    assert 2.5 <= clock[0] <= 3.5


OLD = "1234567890abcdef"
NEW = "abcdef0123456789"


def test_wait_needs_five_answers_of_the_new_commit(clock: list[float]) -> None:
    answers = iter([(7, OLD)] * 4 + [(7, NEW)] * 5)
    model, seen = answering(answers)

    rollout.wait_until_served(model, 7, timeout=30, commit=NEW)

    assert len(seen) == 9
    assert clock[0] == 8


def test_wait_gives_up_when_the_old_commit_stays(clock: list[float]) -> None:
    model, seen = answering(iter([(7, OLD)] * 20))

    with pytest.raises(rollout.NotServedError) as error:
        rollout.wait_until_served(model, 7, timeout=3, commit=NEW)

    message = (
        "version 7 of commit abcdef0 is not served after 3 s, "
        "last seen: version 7 of commit 1234567"
    )
    assert message in str(error.value)
    assert clock[0] >= 3
    assert len(seen) >= 2


def test_wait_gives_up_when_the_server_gives_no_commit(clock: list[float]) -> None:
    model, _ = answering(iter([7] * 20))

    with pytest.raises(rollout.NotServedError) as error:
        rollout.wait_until_served(model, 7, timeout=3, commit=NEW)

    message = "version 7 of commit abcdef0 is not served after 3 s, last seen: version 7"
    assert str(error.value) == message
    assert clock[0] >= 3
