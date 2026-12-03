"""Synthetic integer-share, dividend, T+1 and unresolved-action checks."""

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from .strict_share_portfolio import run_share_portfolio


def main():
    dates = pd.bdate_range("2025-06-02", periods=9)
    codes = [f"SH600{i:03d}" for i in range(12)]
    close = pd.DataFrame(10., index=dates, columns=codes)
    opening = close.copy()
    close.loc[dates[2]:, codes[0]] = 9.
    opening.loc[dates[2]:, codes[0]] = 9.
    volume = pd.DataFrame(1e6, index=dates, columns=codes)
    factor = pd.DataFrame(1., index=dates, columns=codes)
    factor.loc[dates[2]:, codes[0]] = 10 / 9
    eligible = pd.DataFrame(True, index=dates, columns=codes)
    eligible.loc[dates[2]:, codes[1]] = False
    volume.loc[dates[3], codes[1]] = 0.
    upper = pd.DataFrame(100., index=dates, columns=codes)
    lower = pd.DataFrame(1., index=dates, columns=codes)
    scores = pd.DataFrame([list(range(12, 0, -1))] * len(dates), index=dates, columns=codes)
    predictions = scores.stack().rename("momentum").to_frame()
    predictions.index.names = ["datetime", "instrument"]
    predictions["fold"] = "A"
    dividend = CashDistribution(codes[0], "2025-06-03", "2025-06-04", "2025-06-06", 1.)
    result = run_share_portfolio(predictions, opening, close, volume, factor, eligible, upper, lower,
                                 [dividend], "momentum", "A")
    trades, daily, positions = result["trades"], result["daily"], result["positions"]
    assert trades.loc[trades.date.eq("2025-06-03"), "shares"].sum() > 0
    assert not trades.duplicated(["date", "code", "side"]).any()
    assert trades.shares.map(lambda n: isinstance(n, (int, np.integer))).all()
    assert trades.loc[(trades.code == codes[1]) & (trades.side == "sell"), "date"].iloc[0] == "2025-06-06"
    assert daily.loc["2025-06-04", "receivable"] == positions.loc[dates[1], codes[0]]
    assert daily.loc["2025-06-04", "tax_liability"] == .2 * positions.loc[dates[1], codes[0]]
    assert result["unresolved_actions"].empty
    flows = trades.groupby("date").cash_change.sum().reindex(daily.index, fill_value=0.)
    reconstructed = 200_000. + flows.cumsum() + daily.dividend_cash.cumsum() - daily.tax_paid.cumsum()
    np.testing.assert_allclose(reconstructed, daily.cash, atol=1e-7)
    for row in trades.loc[trades.side.eq("sell")].itertuples():
        j = dates.get_loc(pd.Timestamp(row.date))
        assert row.shares <= positions.iloc[j - 1][row.code]
    unknown = run_share_portfolio(predictions, opening, close, volume, factor, eligible, upper, lower,
                                  [], "momentum", "A")
    assert codes[0] in unknown["unresolved_actions"].code.tolist()

    one = ["SH600000"]
    limit_open = pd.DataFrame(np.float32([7.37, 8.11, 8.11, 8.11, 8.11, 8.11, 8.11, 8.11, 8.11]), index=dates, columns=one)
    limit_volume = pd.DataFrame(1e6, index=dates, columns=one)
    limit_factor = pd.DataFrame(1., index=dates, columns=one)
    limit_eligible = pd.DataFrame(True, index=dates, columns=one)
    exact_upper = pd.DataFrame(8.11, index=dates, columns=one)
    exact_lower = pd.DataFrame(1., index=dates, columns=one)
    limit_scores = pd.DataFrame(1., index=dates, columns=one).stack().rename("momentum").to_frame()
    limit_scores.index.names = ["datetime", "instrument"]
    limit_scores["fold"] = "A"
    blocked = run_share_portfolio(limit_scores, limit_open, limit_open, limit_volume, limit_factor,
                                  limit_eligible, exact_upper, exact_lower, [], "momentum", "A")
    assert blocked["trades"].empty

    lower_open = pd.DataFrame(np.float32([50.02, 50.02, 45.02, 45.03, 45.03, 45.03, 45.03, 45.03, 45.03]), index=dates, columns=one)
    lower_eligible = limit_eligible.copy()
    lower_eligible.loc[dates[1]:] = False
    exact_lower.loc[dates[2], one[0]] = 45.02
    lower_book = run_share_portfolio(limit_scores, lower_open, lower_open, limit_volume, limit_factor,
                                     lower_eligible, exact_upper * 10, exact_lower, [], "momentum", "A")
    assert lower_book["trades"].loc[lower_book["trades"].side.eq("sell"), "date"].tolist() == ["2025-06-05"]
    print("passed: integer shares, T+1, zero-volume blocking, dividend tax, unresolved factor and exact-fen limit cases")


if __name__ == "__main__":
    main()
