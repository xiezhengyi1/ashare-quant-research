"""Post-trade audit of whether a simulated fill could be at its one-sided daily band."""
import argparse
from pathlib import Path

import pandas as pd
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("provider",type=Path)
    parser.add_argument("trades",type=Path)
    args = parser.parse_args()
    trades = pd.read_csv(args.trades,parse_dates=["date"])
    if "phase" in trades:
        trades = trades.loc[(trades.phase==0) & (trades.case=="base")].copy()
    panel = Panel(args.provider)
    codes = sorted(trades.code.unique())
    bounds = dict(codes=codes,start=trades.date.min(),end=trades.date.max(),use_cache=False)
    factor = panel.load("factor",**bounds)
    high = (panel.load("high",**bounds)/factor).round(2)
    low = (panel.load("low",**bounds)/factor).round(2)
    tests = []
    for tr in trades.itertuples():
        if tr.side=="buy":
            inside = high.at[tr.date,tr.code] > tr.price+.004
        else:
            inside = low.at[tr.date,tr.code] < tr.price-.004
        tests.append(bool(inside))
    trades["intraday_two_sided_evidence"] = tests
    dest = HERE / f"fill_price_bounds_to_{panel.calendar.max().date()}.csv"
    trades.to_csv(dest,index=False)
    print(trades.groupby(["side","intraday_two_sided_evidence"]).size())


if __name__ == "__main__":
    main()
