Ranks the 30 stocks of the VN30 index by how much their prices may change over the next $horizon sessions.

**Use it to** compare the stocks of one evening with each other.

**Do not use it to**

- decide what to buy. In the only final check so far, on the sessions of 2026, LightGBM ranked the stocks no better than chance (rank_ic -0.005). Following it would have lost 15.2% a year after costs, against 12.2% for holding all 30 stocks.
- tell whether one price goes up or down. It was right in $direction of the cases, like a coin.
- predict stocks outside the VN30, or another number of sessions.

**It does not know** news, financial reports, or anything else but past prices and volumes. Many stocks often get exactly the same prediction.

| | |
| --- | --- |
| Learned from | $rows rows of $symbols stocks, $train_start to $train_end |
| Kind of model | $model with $features features |
| rank_ic, how well it ranks | $rank_ic (0 is chance, 1 is perfect) |
| mae, how far off it is on average | $mae |
| Scores measured on | $first_test to $last_test, always on sessions after the ones it had learned from |
| Weakest period | $worst_period, rank_ic $worst_rank_ic |
| Code | [$commit](https://github.com/Hoangvu75/stock-prediction/tree/$commit_full) |

The scores belong to the recipe. This version has also learned from the sessions that they were measured on. They are probably too good: until February 2026 the list of VN30 stocks is the list of that month, so the stocks that did badly and left the index are missing.
