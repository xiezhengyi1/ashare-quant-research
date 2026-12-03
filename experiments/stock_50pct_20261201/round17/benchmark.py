"""Continuous 2026 buy-and-hold benchmark with two independent sleeves."""

from pathlib import Path

import pandas as pd

from ..round15.train.train import metrics
from .validation import load_frames


HERE = Path(__file__).resolve().parent
INITIAL = 100_000
BUY_RATE = .0005 + .00001


def hold(code, data):
    cash, shares = INITIAL, 0
    rows = []
    for i, (day, b) in enumerate(data.iterrows()):
        dividend = shares * b.cash_dividend_per_share
        credit = round(shares * (b.share_multiplier - 1))
        cash += dividend
        shares += credit
        order, cost = 0, 0.
        if i == 0:
            assert b.tradable and b.volume > 0 and b.fill < b.limit_up
            lots = int((cash - 5) / (100 * b.limit_up * (1 + BUY_RATE)))
            assert lots >= (2 if code == "688825" else 1)
            order = lots * 100
            cost = 5 + order * b.fill * BUY_RATE
            shares += order
            cash -= order * b.fill + cost
        rows.append(dict(date=day, code=code, model="buy_hold", order=order, fill=b.fill,
                         prior_ref=b.prev_close, limit_up=b.limit_up, share_credit=credit,
                         dividend=dividend, costs=cost, tax=0., shares=shares, cash=cash,
                         close=b.close, nav=cash + shares * b.close))
    return pd.DataFrame(rows).set_index("date")


def main():
    frames, _, calendar = load_frames()
    primary, other = frames["300308"], frames["688825"]
    assert primary.index[0] == pd.Timestamp("2026-01-05")
    assert other.index[0] == pd.Timestamp("2026-08-19")
    a = hold("300308", primary)
    b = hold("688825", other)
    cash_dates = calendar.difference(b.index).rename("date")
    cash = pd.DataFrame(dict(code="688825", model="buy_hold", order=0, share_credit=0,
                             dividend=0., costs=0., tax=0., shares=0, cash=INITIAL,
                             nav=INITIAL), index=cash_dates)
    ledger = pd.concat([a, cash, b]).sort_index().reset_index()
    ledger.to_csv(HERE / "benchmark_accounts.csv", index=False)
    summaries = [dict(sleeve="portfolio", **metrics(ledger, 2 * INITIAL))]
    summaries.extend(dict(sleeve=code, **metrics(book, INITIAL))
                     for code, book in ledger.groupby("code"))
    summary = pd.DataFrame(summaries)
    summary.to_csv(HERE / "benchmark.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
