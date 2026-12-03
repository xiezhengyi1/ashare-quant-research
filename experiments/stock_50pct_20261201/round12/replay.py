"""Test actual gap-downs followed by an intraday recovery above the opening price."""
from pathlib import Path

import pandas as pd

from ..round10.replay import PAIRS
from ..round11.replay import load as signal_panel


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def bars(code, minute):
    old = pd.read_csv(PROJECT / "round10/spot" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    fresh = pd.read_csv(PROJECT / "round11/fresh/spot.csv", dtype={"code": str}, parse_dates=["date"])
    day = pd.concat([old, fresh.query("code == @code").set_index("date")]).sort_index()
    if code == "300308":
        warmup = pd.read_csv(ROOT / "warmup_300308.csv", parse_dates=["date"]).set_index("date")
        day = pd.concat([warmup, day])
    history = (day.close / day.prev_close).cumprod()
    day["ma5"] = history.rolling(5).mean().shift()
    day["ma20"] = history.rolling(20).mean().shift()
    signal = signal_panel(code, True)
    day["perp_return"] = signal.perp_before_auction / signal.perp_at_prev_close - 1
    return day.join(minute, how="inner", validate="one_to_one").sort_index()


def simulate(code, data, name):
    cash, shares, pending_tax_base, last_equity = 100000., 0, 0., 100000.
    buy_day = None
    rows = []
    for day, b in data.iterrows():
        assert b.tradable == 1 and b.share_multiplier == 1
        assert b.low <= b.confirm <= b.high and b.low <= b.fill <= b.high and b.volume > 0
        distribution = shares * b.cash_dividend_per_share
        cash += distribution
        pending_tax_base += distribution
        uptrend = b.ma5 > b.ma20
        low_open = b.open < b.prev_close
        bounce = b.confirm > b.open
        cap = b.prev_close
        alert = b.perp_return < 0
        eligible = low_open and uptrend and bounce and (name == "all_low" or alert)
        qty, cost, tax = 0, 0., 0.
        if not shares and eligible and b.fill < cap and b.fill < b.limit_up:
            lots = int((cash - 5) / (100 * cap * 1.00051))
            if lots >= (2 if code == "688825" else 1):
                qty = lots * 100
                buy_day = day
        elif shares and b.ma5 <= b.ma20 and b.fill > b.limit_down:
            assert day > buy_day
            qty = -shares
            tax = pending_tax_base * (.2 if day <= buy_day + pd.DateOffset(months=1) else .1)
            pending_tax_base = 0.
        if qty:
            cost = 5 + abs(qty) * b.fill * (.00051 + (.0005 if qty < 0 else 0))
            shares += qty
            cash -= qty * b.fill + cost + tax
        nav = cash + shares * b.close
        assert cash >= 0 and shares >= 0
        rows.append(dict(date=day, code=code, model=name, prior_ref=b.prev_close, opening=b.open,
                         ma5=b.ma5, ma20=b.ma20, confirm=b.confirm, fill=b.fill, close=b.close,
                         alert=alert, low_open=low_open, uptrend=uptrend, bounce=bounce,
                         eligible=eligible, under_cap=b.fill < cap, order=qty, costs=cost,
                         dividend=distribution, tax=tax, shares=shares, cash=cash,
                         participation=abs(qty)/b.volume, pnl=nav-last_equity, nav=nav))
        last_equity = nav
    return rows


def main():
    minute = pd.read_csv(ROOT / "intraday.csv", dtype={"code":str}, parse_dates=["date"])
    dates = minute.pivot(index="date", columns="code", values="fill").dropna().index
    dates = dates[(dates >= "2026-08-19") & (dates <= "2026-12-01")]
    calendar = signal_panel("300308", True).loc[dates.min():dates.max()].index
    assert dates.equals(calendar), "Full paired coverage needed between the first and last observed date"
    rows = []
    for code in PAIRS:
        data = bars(code, minute.query("code == @code").set_index("date")[["confirm","fill","volume"]]).loc[dates]
        assert data.perp_return.notna().all()
        for name in ("all_low", "alert_low"):
            rows.extend(simulate(code, data, name))
    ledger = pd.DataFrame(rows)
    ledger.to_csv(ROOT / "accounts.csv", index=False)
    stats = []
    for name, book in ledger.groupby("model"):
        nav = book.groupby("date").nav.sum()
        for code, single in book.groupby("code"):
            last = single.iloc[-1]
            assert abs(last.cash - (100000 + (single.dividend-single.tax-single.costs-single.order*single.fill).sum())) < 1e-7
            assert single.order.sum() == last.shares
        stats.append(dict(model=name, days=len(nav), start=nav.index.min().date(), end=nav.index.max().date(),
                          low=int(book.low_open.sum()), low_trend=int((book.low_open & book.uptrend).sum()),
                          low_trend_bounce=int((book.low_open & book.uptrend & book.bounce).sum()),
                          eligible=int(book.eligible.sum()), under_cap=int((book.eligible & book.under_cap).sum()),
                          buys=int((book.order>0).sum()), sells=int((book.order<0).sum()),
                          final=nav.iloc[-1], ret=nav.iloc[-1]/200000-1,
                          drawdown=(nav/nav.cummax().clip(lower=200000)-1).min(),
                          costs=book.costs.sum(), tax=book.tax.sum(), max_participation=book.participation.max()))
    summary = pd.DataFrame(stats)
    summary.to_csv(ROOT / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
