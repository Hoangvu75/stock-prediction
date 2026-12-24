"""What the predictions would have earned after costs, had they been traded.

The rule is fixed in advance and never tuned: hold the TOP stocks with the highest prediction, and
choose again every HORIZON sessions.
"""

import numpy as np
import pandas as pd

from stock_prediction.target import HORIZON

TOP = 5
# Assumptions, as a share of the traded value: a common broker fee, paid on both sides, and the
# personal income tax on every sale. Slippage is not included.
FEE = 0.0015
SALE_TAX = 0.001
SESSIONS_PER_YEAR = 250


def _weights(predictions: pd.DataFrame, top: int) -> pd.DataFrame:
    """1/top for each of the `top` highest predictions of a date.

    Stocks that tie for the last places share them, so a model that predicts the same for every
    stock holds the whole market. That makes the zero model the benchmark.
    """
    first = predictions.rank(axis=1, ascending=False, method="min")
    last = predictions.rank(axis=1, ascending=False, method="max")
    places = ((top + 1 - first) / (last - first + 1)).clip(0, 1)
    return places.fillna(0) / top


def backtest(predictions: pd.DataFrame, prices: pd.DataFrame, top: int = TOP) -> pd.DataFrame:
    """One row per model, start and holding period, with its return before and after costs.

    The first session to trade on is arbitrary, so every one of the HORIZON possible starts is
    a portfolio of its own.
    """
    opens = prices.pivot(index="date", columns="symbol", values="open")
    # A prediction exists only after the close, so the first price it can trade at is the next open
    returns = opens.shift(-HORIZON - 1) / opens.shift(-1) - 1
    results = []
    for model, rows in predictions.groupby("model", sort=False):
        scores = rows.pivot(index="date", columns="symbol", values="prediction")
        earned = returns.reindex(index=scores.index, columns=scores.columns)
        scores = scores.where(earned.notna()).dropna(how="all")
        for start in range(HORIZON):
            held = _weights(scores.iloc[start::HORIZON], top)
            # Weights drift apart while held; trading them back to equal is not charged
            change = held - held.shift(fill_value=0)
            bought, sold = change.clip(lower=0).sum(axis=1), -change.clip(upper=0).sum(axis=1)
            gross = (held * earned.loc[held.index].fillna(0)).sum(axis=1)
            costs = bought * FEE + sold * (FEE + SALE_TAX)
            results.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "start": start,
                        "date": held.index,
                        "gross": gross.to_numpy(),
                        "net": ((1 - costs) * (1 + gross) - 1).to_numpy(),
                        "bought": bought.to_numpy(),
                    }
                )
            )
    return pd.concat(results, ignore_index=True)


def _total(returns: pd.Series) -> float:
    return float(np.prod(1 + returns.to_numpy(dtype="float64")) - 1)


def _annual(returns: pd.Series) -> float:
    years = len(returns) * HORIZON / SESSIONS_PER_YEAR
    return float((1 + _total(returns)) ** (1 / years) - 1)


def _max_drawdown(returns: pd.Series) -> float:
    value = np.cumprod(np.concatenate([[1.0], 1 + returns.to_numpy(dtype="float64")]))
    return float((value / np.maximum.accumulate(value) - 1).min())


def summarise(periods: pd.DataFrame) -> pd.DataFrame:
    """Per model, averaged over the starts: yearly return, share replaced, and worst loss."""
    portfolios = periods.groupby(["model", "start"], sort=False)
    table = pd.DataFrame(
        {
            "annual_gross": portfolios["gross"].apply(_annual),
            "annual_net": portfolios["net"].apply(_annual),
            # The first purchase is not turnover
            "turnover": portfolios["bought"].apply(lambda bought: bought.iloc[1:].mean()),
            "max_drawdown": portfolios["net"].apply(_max_drawdown),
        }
    )
    return table.groupby(level="model", sort=False).mean()


def yearly(periods: pd.DataFrame) -> pd.DataFrame:
    """Return after costs per calendar year (rows) and model (columns), averaged over the starts.

    One good year can carry the total, which this makes visible.
    """
    year = periods["date"].dt.year.rename("year")
    grown = periods.groupby([year, "model", "start"])["net"].apply(_total).rename("net")
    table = grown.reset_index().pivot_table(index="year", columns="model", values="net")
    return table[list(periods["model"].unique())]
