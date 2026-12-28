"""Compare two versions of the model by training each of them with several seeds.

The same code, data and features move rank_ic by about 0.01 when only the seed of LightGBM
changes. One number for each side cannot tell an improvement from that noise.
"""

import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from os import cpu_count
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from stock_prediction.evaluation import score, walk_forward
from stock_prediction.models import LightGbmModel

# An honest model for this problem reaches about 0.05
TOO_GOOD = 0.15
# The answers of neighbouring sessions overlap, so a draw keeps them together
BLOCK = 20
DRAWS = 10_000
DRAW_SEED = 0
COLUMNS = ["seed", "symbol", "date", "prediction", "target"]


@dataclass(frozen=True)
class Comparison:
    old_mean: float
    new_mean: float
    old_low: float
    old_high: float
    new_low: float
    new_high: float
    old_sessions: int
    new_sessions: int
    old_rows: int
    new_rows: int
    old_seeds: int
    new_seeds: int
    shared_rows: int
    same_answers: bool
    difference: float
    low: float
    high: float


def _one_seed(data: pd.DataFrame, params: Mapping[str, Any], seed: int) -> pd.DataFrame:
    make_model = partial(LightGbmModel, **{**params, "random_state": seed})
    predictions = walk_forward(data, {"lightgbm": make_model})
    out = predictions.loc[:, ["symbol", "date", "prediction", "target"]].copy()
    out.insert(0, "seed", seed)
    return out


def seed_scores(data: pd.DataFrame, params: Mapping[str, Any], seeds: int) -> pd.DataFrame:
    """Walk-forward predictions of LightGBM for seeds 0 .. seeds-1, one row per seed and stock."""
    if seeds < 1:
        raise ValueError("need at least one seed")
    workers = min(seeds, cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        frames = list(pool.map(partial(_one_seed, data, params), range(seeds)))
    scores = pd.concat(frames, ignore_index=True)
    scores["seed"] = scores["seed"].astype("int16")
    scores["symbol"] = scores["symbol"].astype("category")
    return scores[COLUMNS]


def _require(side: pd.DataFrame, name: str) -> None:
    if side.empty:
        raise ValueError(f"{name} has no scores")
    missing = [column for column in COLUMNS if column not in side.columns]
    if missing:
        raise ValueError(f"{name} is missing {', '.join(missing)}")


def _require_same_rows(side: pd.DataFrame, name: str) -> None:
    seeds = int(side["seed"].nunique())
    counts = side.groupby("seed", sort=False).size()
    duplicated = bool(side.duplicated(["seed", "symbol", "date"]).any())
    per_pair = side.groupby(["symbol", "date"], sort=False, observed=True).size()
    aligned = int(counts.nunique()) == 1 and not duplicated and bool((per_pair == seeds).all())
    if not aligned:
        raise ValueError(f"{name} does not have the same rows for every seed")


def _pairs(side: pd.DataFrame) -> pd.DataFrame:
    first = side["seed"].iloc[0]
    pairs: pd.DataFrame = side.loc[side["seed"] == first, ["symbol", "date"]].copy()
    pairs["symbol"] = pairs["symbol"].astype(str)
    return pairs


def _restrict(side: pd.DataFrame, shared: pd.DataFrame) -> pd.DataFrame:
    keyed = side.copy()
    keyed["symbol"] = keyed["symbol"].astype(str)
    return keyed.merge(shared, on=["symbol", "date"], how="inner")


def _daily(side: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for seed, rows in side.groupby("seed", sort=True):
        daily = score(rows, ["date"])[["date", "rank_ic"]]
        daily.insert(0, "seed", seed)
        frames.append(daily)
    return pd.concat(frames, ignore_index=True)


def _answers_agree(old: pd.DataFrame, new: pd.DataFrame, shared: pd.DataFrame) -> bool:
    old_first = old["seed"].iloc[0]
    new_first = new["seed"].iloc[0]
    left = old.loc[old["seed"] == old_first, ["symbol", "date", "target"]].copy()
    right = new.loc[new["seed"] == new_first, ["symbol", "date", "target"]].copy()
    left["symbol"] = left["symbol"].astype(str)
    right["symbol"] = right["symbol"].astype(str)
    paired = (
        shared.merge(left, on=["symbol", "date"], how="left")
        .merge(right, on=["symbol", "date"], how="left", suffixes=("_old", "_new"))
        .sort_values(["symbol", "date"], ignore_index=True)
    )
    return bool(
        np.allclose(
            paired["target_old"].to_numpy(),
            paired["target_new"].to_numpy(),
            rtol=1e-9,
            atol=1e-12,
        )
    )


def _seed_means(side: pd.DataFrame) -> pd.Series:
    return side.groupby("seed", sort=True)["rank_ic"].mean()


def _per_session(side: pd.DataFrame) -> pd.Series:
    averaged: pd.Series = side.groupby("date", sort=True)["rank_ic"].mean()
    return averaged


def _interval(difference: npt.NDArray[np.float64]) -> tuple[float, float]:
    n = len(difference)
    blocks = math.ceil(n / BLOCK)
    starts = np.random.default_rng(DRAW_SEED).integers(0, n - BLOCK + 1, size=(DRAWS, blocks))
    index = starts[:, :, None] + np.arange(BLOCK)
    drawn = difference[index].reshape(DRAWS, blocks * BLOCK)[:, :n]
    low, high = np.percentile(drawn.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def compare(old: pd.DataFrame, new: pd.DataFrame) -> Comparison:
    """Means, spread across seeds, and a 95% interval of the difference on the shared rows."""
    _require(old, "old")
    _require(new, "new")
    _require_same_rows(old, "old")
    _require_same_rows(new, "new")
    old_pairs, new_pairs = _pairs(old), _pairs(new)
    shared = old_pairs.merge(new_pairs, on=["symbol", "date"], how="inner")
    shared_sessions = int(shared["date"].nunique())
    if shared_sessions < BLOCK:
        raise ValueError(f"only {shared_sessions} sessions in common, need {BLOCK}")
    old_daily = _daily(_restrict(old, shared))
    new_daily = _daily(_restrict(new, shared))
    old_means, new_means = _seed_means(old_daily), _seed_means(new_daily)
    old_session, new_session = _per_session(old_daily), _per_session(new_daily)
    common = old_session.index.intersection(new_session.index).sort_values()
    low, high = _interval((new_session.loc[common] - old_session.loc[common]).to_numpy())
    return Comparison(
        old_mean=float(old_means.mean()),
        new_mean=float(new_means.mean()),
        old_low=float(old_means.min()),
        old_high=float(old_means.max()),
        new_low=float(new_means.min()),
        new_high=float(new_means.max()),
        old_sessions=int(old["date"].nunique()),
        new_sessions=int(new["date"].nunique()),
        old_rows=len(old_pairs),
        new_rows=len(new_pairs),
        old_seeds=int(old["seed"].nunique()),
        new_seeds=int(new["seed"].nunique()),
        shared_rows=len(shared),
        same_answers=_answers_agree(old, new, shared),
        difference=float(new_means.mean() - old_means.mean()),
        low=low,
        high=high,
    )


def _number(value: float) -> str:
    return f"{value:.4f}"


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def _count(value: int) -> str:
    return f"{value:,}"


def _trainings(result: Comparison) -> str:
    if result.old_seeds == result.new_seeds:
        return str(result.old_seeds)
    return f"{result.old_seeds} and {result.new_seeds}"


def _shared_line(result: Comparison) -> str | None:
    if result.old_rows == result.shared_rows == result.new_rows:
        return None
    parts = [f"Compared on the {_count(result.shared_rows)} predictions that both sides have."]
    missing_on_new = result.old_rows - result.shared_rows
    missing_on_old = result.new_rows - result.shared_rows
    if missing_on_new:
        parts.append(
            f"This pull request has no prediction for {_count(missing_on_new)} that main has."
        )
    if missing_on_old:
        parts.append(
            f"Main has no prediction for {_count(missing_on_old)} that this pull request has."
        )
    return " ".join(parts)


def _sentence(result: Comparison) -> str:
    gap = (
        f"The difference is {_signed(result.difference)}, and luck alone moves it anywhere "
        f"between {_signed(result.low)} and {_signed(result.high)}."
    )
    if result.new_mean > TOO_GOOD:
        return (
            "**Too good to be true.** An honest model for this problem reaches about 0.05. "
            "Look for a feature that knows the future before anything else."
        )
    if not result.same_answers:
        return (
            "**The scores cannot be compared.** The two sides have different answers "
            "(`target`) for the same stock and day."
        )
    if result.difference == result.low == result.high == 0:
        return "**Exactly the same.** Every training gives the same scores on both sides."
    if result.low <= 0 <= result.high:
        return f"**Nobody can tell.** {gap} Decide by the reason for the change, not by the score."
    if result.low > 0:
        return f"**Probably better.** {gap} Ask how many ideas were tried before this one."
    return f"**Probably worse.** {gap} A repair of a wrong number can still be right to merge."


def comment(result: Comparison) -> str:
    """Markdown for a reader who knows operations and only a little machine learning."""
    n = _trainings(result)
    table = "\n".join(
        [
            "## Is the model better?",
            "",
            "| | main | this pull request |",
            "| --- | --- | --- |",
            (
                f"| `rank_ic`, average of {n} trainings | {_number(result.old_mean)} | "
                f"{_number(result.new_mean)} |"
            ),
            (
                f"| Lowest and highest of the {_trainings(result)} | "
                f"{_number(result.old_low)} to {_number(result.old_high)} | "
                f"{_number(result.new_low)} to {_number(result.new_high)} |"
            ),
            (
                f"| Sessions, predictions | {_count(result.old_sessions)}, "
                f"{_count(result.old_rows)} | {_count(result.new_sessions)}, "
                f"{_count(result.new_rows)} |"
            ),
        ]
    )
    shared = _shared_line(result)
    if shared is None:
        return f"{table}\n\n{_sentence(result)}\n"
    return f"{table}\n\n{shared}\n\n{_sentence(result)}\n"
