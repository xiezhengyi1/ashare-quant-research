"""Calculate dated, nonannualized results from one exported cash account."""
import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(daily_path, trades_path):
    daily = pd.read_csv(daily_path, parse_dates=["date"]).set_index("date")
    trades = pd.read_csv(trades_path, parse_dates=["date"])
    nav = daily.nav
    assert nav.index.is_unique and nav.index.is_monotonic_increasing and nav.gt(0).all()
    assert nav.iloc[0] == 200000 and daily.cash.ge(-1e-7).all()
    assert trades.date.isin(nav.index).all()
    drawdown = nav / nav.cummax() - 1
    trough = drawdown.idxmin()
    peak = nav.loc[:trough].idxmax()
    quarter_ends = nav.groupby(nav.index.to_period("Q")).last()
    quarter_returns = quarter_ends / quarter_ends.shift(fill_value=200000) - 1
    result = dict(first=str(nav.index[0].date()), last=str(nav.index[-1].date()), sessions=len(nav),
                  initial=nav.iloc[0], terminal=nav.iloc[-1], net_return=nav.iloc[-1] / 200000 - 1,
                  max_drawdown=drawdown.min(), peak=str(peak.date()), trough=str(trough.date()),
                  trades=len(trades), total_fee=trades.fee.sum(), terminal_cash=daily.cash.iloc[-1],
                  quarterly_returns={str(k): v for k, v in quarter_returns.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily", type=Path)
    parser.add_argument("trades", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.daily, args.trades), indent=2))
