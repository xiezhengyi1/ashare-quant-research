"""Verify the archived results or replay a frozen rule on locally acquired data."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.stock_50pct_20261201.round18 import replay
from experiments.stock_50pct_20261201.round18.freeze import HERE


def verify():
    replay.verify_files(json.loads((HERE / "rule_lock.json").read_bytes()))
    for stage in ("train", "test"):
        folder = HERE / stage
        audit = pd.read_csv(folder / "audit_summary.csv").set_index(["year", "rule"])
        stocks = pd.read_csv(folder / "audit_stocks.csv").groupby(["year", "rule"])
        daily = pd.read_csv(folder / "portfolio_nav.csv").sort_values("date").groupby(["year", "rule"])
        for key, series in daily.nav:
            row = audit.loc[key]
            expected = [series.iloc[-1], 200_000 + stocks.get_group(key).net_pnl.sum(),
                        100 * (1 - series / series.cummax().clip(lower=200_000)).max()]
            np.testing.assert_allclose(expected, [row.end_nav, row.end_nav, row.max_drawdown_pct],
                                       rtol=0, atol=0.00001)
    result = audit.loc[(2026, "atr2")]
    print(f"2026 ATR2: CNY {result.end_nav:,.2f}, net {result.return_pct:.2f}%, "
          f"max drawdown {result.max_drawdown_pct:.2f}%")


def run(stage):
    calendar = pd.read_csv(HERE / "data" / stage / "source/calendar.csv", parse_dates=["calendar_date"])
    sessions = calendar.loc[calendar.is_trading_day.eq(1), "calendar_date"]

    def provider_calendar(year):
        return pd.DatetimeIndex(sessions[sessions.dt.year.eq(year)], name="date")

    # The publication uses the provider's session calendar in place of the prior research archive.
    replay.calendar = provider_calendar
    replay.main(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "train", "test"))
    mode = parser.parse_args().mode
    if mode == "verify":
        verify()
    else:
        run(mode)
