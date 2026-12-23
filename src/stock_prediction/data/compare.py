"""Cross-check two price sources."""

import pandas as pd

RETURN_TOLERANCE = 0.01


def compare_sources(primary: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Count disagreements per symbol over the period that both sources cover.

    Daily returns are compared instead of prices: each source adjusts history from its own
    reference point, so levels can differ while the returns agree.
    """
    rows = []
    for symbol, ours in primary.groupby("symbol"):
        theirs = other[other["symbol"] == symbol]
        if theirs.empty:
            continue
        start = max(ours["date"].min(), theirs["date"].min())
        a = ours[ours["date"] >= start].set_index("date")
        b = theirs[theirs["date"] >= start].set_index("date")
        traded = b[b["volume"] > 0]

        both = a.index.intersection(b.index)
        gap = a.loc[both, "close"].pct_change() - b.loc[both, "close"].pct_change()
        rows.append(
            {
                "symbol": symbol,
                "sessions": len(a),
                "missing_in_primary": len(traded.index.difference(a.index)),
                "missing_in_other": len(a.index.difference(b.index)),
                "non_sessions_in_other": len(b.index.difference(a.index).difference(traded.index)),
                "return_mismatches": int((gap.abs() > RETURN_TOLERANCE).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("symbol")
