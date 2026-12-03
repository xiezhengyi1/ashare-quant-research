"""Synthetic timing, selection, suspension and fee checks for the diagnostic."""

import numpy as np
import pandas as pd

from .portfolio_train_diagnostic import run_single_fold, simulate


def main():
    dates = pd.bdate_range("2025-06-02", periods=10)
    codes = [f"SH600{i:03d}" for i in range(13)]
    close = pd.DataFrame(10., index=dates, columns=codes)
    opening = close.copy()
    volume = pd.DataFrame(1000., index=dates, columns=codes)
    eligible = pd.DataFrame(True, index=dates, columns=codes)
    scores = pd.DataFrame([list(range(13, 0, -1))] * len(dates), index=dates, columns=codes)
    scores.loc[dates[5]:, codes[11:]] = [30., 29.]
    result, _, fills = simulate(dates, codes, opening, close, volume, scores, eligible, "lgb", "A", 0, "base")
    trades = pd.DataFrame(fills)
    assert len(trades.loc[trades.date == str(dates[1].date())]) == 10
    rotation = trades.loc[(trades.date == str(dates[6].date())) & trades.reason.eq("rotation")]
    assert rotation.side.value_counts().to_dict() == {"sell": 2, "buy": 2}
    assert (trades.signal_date < trades.date).all() and result["ending_holdings"] == 10
    np.testing.assert_allclose(trades.fee, 5 + trades.notional * (.0005 + .00001 + (trades.side == "sell") * .0005))
    assert not trades.duplicated(["date", "code", "side"]).any()
    for row in trades.loc[trades.side.eq("sell")].itertuples():
        previous = trades.loc[(trades.code == row.code) & (trades.date < row.date)]
        held = (previous.adjusted_shares * np.where(previous.side.eq("buy"), 1., -1.)).sum()
        assert row.adjusted_shares <= held + 1e-9

    delayed, _, fills = simulate(dates, codes, opening, close, volume, scores, eligible, "lgb", "A", 0, "delay_one_session")
    assert min(row["date"] for row in fills) == str(dates[2].date())
    assert delayed["ending_holdings"] == 10

    one_model = scores.stack().rename("ridge").to_frame()
    one_model.index.names = ["datetime", "instrument"]
    one_model["fold"] = "A"
    single, _, _ = run_single_fold(one_model, opening, close, volume, eligible, "ridge", "A")
    assert single["ending_holdings"] == 10

    opening.loc[dates[6]:, codes[0]] = 10.5
    close.loc[dates[6]:, codes[0]] = 10.5
    _, daily, fills = simulate(dates, codes, opening, close, volume, scores, eligible, "lgb", "A", 0, "base")
    rebalance = pd.DataFrame(fills)
    assert ((rebalance.date == str(dates[6].date())) & rebalance.code.eq(codes[0])
            & rebalance.side.eq("sell") & rebalance.reason.eq("rebalance")).any()
    position = rebalance.loc[(rebalance.code == codes[0]) & (rebalance.date <= str(dates[6].date()))]
    quantity = (position.adjusted_shares * np.where(position.side.eq("buy"), 1., -1.)).sum()
    assert abs(quantity * 10.5 / daily[6]["nav"] - .095) < .001

    eligible.loc[dates[2]:, codes[0]] = False
    volume.loc[dates[3], codes[0]] = 0.
    forced, _, fills = simulate(dates, codes, opening, close, volume, scores, eligible, "lgb", "A", 0, "base")
    forced_fills = [row for row in fills if row["reason"] == "forced"]
    assert forced_fills[0]["code"] == codes[0] and forced_fills[0]["date"] == str(dates[4].date())
    assert forced["forced_exit_blocked"] >= 1
    print("passed: next-open and delayed timing; max two pool replacements; per-trade fees; forced exit preserves suspended holding")


if __name__ == "__main__":
    main()
