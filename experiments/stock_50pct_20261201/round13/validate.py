"""Replay the training-selected exit and the fixed comparator on round 12 inputs."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from ..round12.replay import PAIRS, bars


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "round12"


def account(code, frame, entry, exit_rule, slip, entry_days=None):
    cash, shares, dividends, basis = 100000., 0, 0., None
    entry_date = None
    history_index = 1.
    rows = []
    for day, b in frame.iterrows():
        distribution = shares * b.cash_dividend_per_share
        cash += distribution
        dividends += distribution
        assert b.share_multiplier == 1 and b.tradable == 1
        prev_index = history_index
        history_index *= b.close / b.prev_close
        lost_support = shares > 0 and prev_index < basis - 1e-12
        trend = b.ma5 > b.ma20
        reason = ""
        qty = 0
        if shares:
            if b.fill > b.limit_down and (b.ma5 <= b.ma20 or (exit_rule == "invalidation" and lost_support)):
                assert day > entry_date
                qty = -shares
                reason = "trend" if b.ma5 <= b.ma20 else "support"
        elif (trend and b.open < b.prev_close and b.confirm > b.open and b.fill < b.prev_close
              and b.fill < b.limit_up and (entry == "all_low" or b.perp_return < 0)
              and (entry_days is None or day in entry_days)):
            lots = int((cash - 5) / (100 * b.prev_close * (1 + slip + .00001)))
            if lots >= (2 if code == "688825" else 1):
                qty = lots * 100
                entry_date = day
                reason = "gap_recovery"
        tax = costs = 0.
        if qty:
            costs = 5 + abs(qty)*b.fill*(slip + .00001 + (.0005 if qty < 0 else 0))
            if qty < 0:
                tax = dividends * (.2 if day <= entry_date + pd.DateOffset(months=1) else .1)
                dividends = 0.
            cash -= qty*b.fill + costs + tax
            shares += qty
        if qty > 0:
            # Available at the signal day's close; first compared on the next session.
            basis = prev_index * b.low / b.prev_close
        rows.append(dict(date=day, code=code, order=qty, reason=reason, fill=b.fill,
                         costs=costs, tax=tax, dividend=distribution, cash=cash, shares=shares,
                         opening=b.open, prior_ref=b.prev_close, close=b.close, nav=cash+shares*b.close))
    return rows


def main():
    lock = json.loads((ROOT/"train/lock.json").read_bytes())
    for name, expected in lock["sha256"].items():
        assert hashlib.sha256((ROOT/"train"/name).read_bytes()).hexdigest() == expected, name
    selected = lock["selected_exit"]
    assert selected in ("ma", "invalidation")
    minute = pd.read_csv(BASE/"intraday.csv", dtype={"code":str}, parse_dates=["date"])
    all_rows = []
    for code in PAIRS:
        frame = bars(code, minute.query("code == @code").set_index("date")[["fill","confirm","volume"]])
        for entry in ("all_low","alert_low"):
            for label, rule, slip in [("original","ma",.0005),("selected",selected,.0005),("stress",selected,.001)]:
                rows = pd.DataFrame(account(code, frame, entry, rule, slip))
                rows["model"] = f"{entry}_{label}"
                all_rows.append(rows)
    book = pd.concat(all_rows)
    baseline = pd.read_csv(BASE/"accounts.csv", dtype={"code":str}, parse_dates=["date"])
    baseline.model += "_original"
    cmp = baseline.merge(book, on=["date","code","model"], validate="one_to_one")
    assert len(cmp) == len(baseline) and (cmp.nav_x-cmp.nav_y).abs().max() < 1e-6
    book.to_csv(ROOT/"accounts.csv", index=False)
    results = []
    for model, group in book.groupby("model"):
        nav = group.groupby("date").nav.sum()
        results.append(dict(model=model, terminal=nav.iloc[-1], net_return=nav.iloc[-1]/200000-1,
                            max_drawdown=(nav/nav.cummax().clip(lower=200000)-1).min(),
                            fills=int(group.order.ne(0).sum()), costs=group.costs.sum(), tax=group.tax.sum()))
    summary = pd.DataFrame(results)
    summary.to_csv(ROOT/"validation.csv", index=False)
    print(summary.round(5).to_string(index=False))
    latest = pd.read_csv(ROOT/"spot_20261202.csv", dtype={"code":str})
    last = book.sort_values("date").groupby(["model","code"]).tail(1)
    day = last.merge(latest, on="code", suffixes=("_prior","_today"), validate="many_to_one")
    # A flat account can be valued exactly without estimating any intraday fill on a high open.
    assert day.shares.eq(0).all() and day.open.ge(day.prev_close).all()
    day[["date_today","model","code","prev_close","open","shares","cash"]].to_csv(ROOT/"next_session.csv", index=False)


if __name__ == "__main__":
    main()
