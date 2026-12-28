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
COLUMNS = ["seed", "date", "rank_ic", "stocks", "target_sum"]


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
    same_exam: bool
    differs: tuple[str, ...]
    difference: float
    low: float
    high: float


def _one_seed(data: pd.DataFrame, params: Mapping[str, Any], seed: int) -> pd.DataFrame:
    make_model = partial(LightGbmModel, **{**params, "random_state": seed})
    predictions = walk_forward(data, {"lightgbm": make_model})
    daily = score(predictions, ["date"])
    counted = predictions.groupby("date", sort=False).agg(
        stocks=("symbol", "size"), target_sum=("target", "sum")
    )
    daily = daily.merge(counted.reset_index(), on="date")
    daily.insert(0, "seed", seed)
    return daily[COLUMNS]


def seed_scores(data: pd.DataFrame, params: Mapping[str, Any], seeds: int) -> pd.DataFrame:
    """Walk-forward rank_ic of LightGBM for seeds 0 .. seeds-1, one row per seed and session."""
    if seeds < 1:
        raise ValueError("need at least one seed")
    workers = min(seeds, cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        frames = list(pool.map(partial(_one_seed, data, params), range(seeds)))
    return pd.concat(frames, ignore_index=True)


def _require(side: pd.DataFrame, name: str) -> None:
    if side.empty:
        raise ValueError(f"{name} has no scores")
    missing = [column for column in COLUMNS if column not in side.columns]
    if missing:
        raise ValueError(f"{name} is missing {', '.join(missing)}")


def _exam(side: pd.DataFrame) -> pd.DataFrame:
    """One row per session: how many stocks, and the sum of the answers."""
    return (
        side.groupby("date", sort=True)
        .agg(
            stocks=("stocks", "first"),
            target_sum=("target_sum", "first"),
            stock_kinds=("stocks", "nunique"),
            sum_kinds=("target_sum", "nunique"),
        )
        .reset_index()
    )


def _close(left: pd.Series, right: pd.Series) -> bool:
    return bool(np.allclose(left.to_numpy(), right.to_numpy(), rtol=1e-9, atol=1e-12))


def _what_differs(old: pd.DataFrame, new: pd.DataFrame) -> tuple[str, ...]:
    old_exam, new_exam = _exam(old), _exam(new)
    differs: list[str] = []
    if not old_exam["date"].equals(new_exam["date"]):
        differs.append("sessions")
    shared = old_exam.merge(new_exam, on="date", suffixes=("_old", "_new"))
    mixed = (
        bool((old_exam["stock_kinds"] > 1).any())
        or bool((new_exam["stock_kinds"] > 1).any())
        or (not shared.empty and not bool((shared["stocks_old"] == shared["stocks_new"]).all()))
    )
    if mixed:
        differs.append("number of stocks")
    answers_changed = (
        bool((old_exam["sum_kinds"] > 1).any())
        or bool((new_exam["sum_kinds"] > 1).any())
        or (not shared.empty and not _close(shared["target_sum_old"], shared["target_sum_new"]))
    )
    if answers_changed:
        differs.append("the answers")
    return tuple(differs)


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
    """Means, spread across seeds, and a 95% interval of the difference on the shared sessions."""
    _require(old, "old")
    _require(new, "new")
    old_daily, new_daily = _per_session(old), _per_session(new)
    shared = old_daily.index.intersection(new_daily.index).sort_values()
    if len(shared) < BLOCK:
        raise ValueError(f"only {len(shared)} sessions in common, need {BLOCK}")
    old_means, new_means = _seed_means(old), _seed_means(new)
    differs = _what_differs(old, new)
    low, high = _interval((new_daily.loc[shared] - old_daily.loc[shared]).to_numpy())
    return Comparison(
        old_mean=float(old_means.mean()),
        new_mean=float(new_means.mean()),
        old_low=float(old_means.min()),
        old_high=float(old_means.max()),
        new_low=float(new_means.min()),
        new_high=float(new_means.max()),
        old_sessions=int(old["date"].nunique()),
        new_sessions=int(new["date"].nunique()),
        old_rows=int(_exam(old)["stocks"].sum()),
        new_rows=int(_exam(new)["stocks"].sum()),
        old_seeds=int(old["seed"].nunique()),
        new_seeds=int(new["seed"].nunique()),
        same_exam=not differs,
        differs=differs,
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


def _sentence(result: Comparison) -> str:
    gap = (
        f"The difference is {_signed(result.difference)}, and luck alone moves it anywhere "
        f"between {_signed(result.low)} and {_signed(result.high)}."
    )
    if not result.same_exam:
        what = ", ".join(result.differs)
        return f"**The scores cannot be compared.** What differs: {what}."
    if result.new_mean > TOO_GOOD:
        return (
            "**Too good to be true.** An honest model for this problem reaches about 0.05. "
            "Look for a feature that knows the future before anything else."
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
    return f"{table}\n\n{_sentence(result)}\n"
