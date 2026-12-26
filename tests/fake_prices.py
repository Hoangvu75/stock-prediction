"""Made-up prices for the tests of the images, written where `ingest` puts the real ones."""

from pathlib import Path

import numpy as np
import pandas as pd

from stock_prediction.universe import Universe

symbols = sorted(Universe.load(Path("config/universe.yaml")).all_symbols())
days = pd.bdate_range("2024-01-01", "2026-03-31").as_unit("us")
moves = np.random.default_rng(0).normal(0, 0.01, (len(symbols), len(days))).clip(-0.05, 0.05)
prices = pd.MultiIndex.from_product([symbols, days], names=["symbol", "date"]).to_frame(index=False)
close = 100 * np.exp(moves.cumsum(axis=1)).ravel()
prices[["open", "high", "low", "close"]] = np.column_stack([close] * 4)
prices.assign(volume=1000).to_parquet("data/raw/prices_dnse.parquet")
