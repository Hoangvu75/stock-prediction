"""What Feast has to know about our features. `feast apply` reads this file."""

from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource, ValueType
from feast.types import Float64

# What version 8 of the model learned from. src/stock_prediction/features.py computes them.
FEATURES = [
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    "volatility_20",
    "range_20",
    "close_to_ma_20",
    "close_to_ma_60",
    "rsi_14",
    "volume_ratio_20",
    "market_ret_1",
    "market_ret_5",
    "market_ret_20",
    "excess_ret_5",
    "excess_ret_20",
    "day_of_week",
    "month",
]

# An entity is what the features describe: here, one stock.
symbol = Entity(
    name="symbol",
    description="A stock, by its symbol on the exchange, for example BSR",
    value_type=ValueType.STRING,
)

# A feature view is a table of features. The timestamp field says when each row became known.
prices = FeatureView(
    name="prices",
    description="The 18 features computed from prices and volumes after every session",
    entities=[symbol],
    source=FileSource(name="prices", path="local/prices.parquet", timestamp_field="known_at"),
    schema=[Field(name=name, dtype=Float64) for name in FEATURES],
    ttl=timedelta(days=14),  # older values are not used: the answer is then empty
)

# A feature service is the list of features that one model needs.
model_v8 = FeatureService(name="model_v8", features=[prices])
model_next = FeatureService(
    name="model_next",
    features=[prices[[name for name in FEATURES if name != "day_of_week"]]],
)

# The exercise with reports: two views of the same file. Only the timestamp field differs.
# `reports` uses the day a report was published. `reports_wrong` uses the last day of the
# quarter, when nobody had seen the report yet.
reports = FeatureView(
    name="reports",
    entities=[symbol],
    source=FileSource(name="reports", path="local/reports.parquet", timestamp_field="published_at"),
    schema=[Field(name="profit_growth", dtype=Float64)],
    ttl=timedelta(days=120),
)
reports_wrong = FeatureView(
    name="reports_wrong",
    entities=[symbol],
    source=FileSource(
        name="reports_wrong", path="local/reports.parquet", timestamp_field="quarter_end"
    ),
    schema=[Field(name="profit_growth", dtype=Float64)],
    ttl=timedelta(days=120),
)
