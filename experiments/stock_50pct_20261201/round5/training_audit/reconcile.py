"""Reconcile the selected 2025 training window from transactions and source prices."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.stock_50pct_20261201.round5.cash_starts import (
    BASE, CONFIG, HERE, STUDY, TRAIN, CashDistribution, prepare, read_events, run_share_portfolio,
)

FIRST, LAST = "2025-01-22", "2025-12-17"
NAME = "peer_diffusion"
OUTPUT = Path(__file__).parent
scores = pd.read_pickle(BASE / "diffusion/scores.pkl")[[NAME]].assign(fold="window").sort_index()
market, _ = prepare(TRAIN, LAST)
market["eligible"] &= scores[NAME].unstack().notna().reindex_like(market["eligible"]).eq(True)
fields = [market[k] for k in ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")]
events, share_events = read_events(STUDY / "round2/data/dividends_2024_2025.csv", fields[4].columns)
events.extend([CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
               CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019)])
events = [e for e in events if FIRST <= e.record_date <= LAST]
share_events = [e for e in share_events if FIRST <= e.record_date <= LAST]
result = run_share_portfolio(scores.loc[FIRST:LAST], *fields, events, NAME, "window",
                             config=CONFIG, share_distributions=share_events)
daily = result["daily"]
trades = result["trades"]
positions = result["positions"]
positions.index = daily.index
positions = positions.loc[:, positions.ne(0).any()]
codes = positions.columns.union(pd.Index(trades.code.unique()))
shares = result["share_journal"]
div = result["dividends"]
tax = result["tax_journal"]
for key in ("daily", "trades", "dividends", "tax_journal", "unresolved_actions", "share_journal"):
    result[key].to_csv(OUTPUT / f"{key}.csv", index=key == "daily")
positions.to_csv(OUTPUT / "positions.csv")

atol = 1e-7
paid = pd.DataFrame(0., index=daily.index, columns=codes)
earned = paid.copy()
known_cash = paid.copy()
ratios = paid.copy()
action_inputs = []
entitlements = defaultdict(list)
share_movements = defaultdict(list)
for e in events:
    if e.code not in positions:
        continue
    held = positions.at[e.record_date, e.code]
    amount = held * e.per_share
    action_inputs.append(dict(kind="cash", **asdict(e), record_shares=int(held), cash_entitlement=amount))
    if e.ex_date in earned.index:
        earned.at[e.ex_date, e.code] += amount
        known_cash.at[e.ex_date, e.code] += e.per_share
    if e.payment_date in paid.index:
        paid.at[e.payment_date, e.code] += amount
    entitlements[e.record_date].append((e.code, e.ex_date, e.payment_date, e.per_share))
for e in share_events:
    if e.code not in positions:
        continue
    held = positions.at[e.record_date, e.code]
    action_inputs.append(dict(kind="shares", **asdict(e), record_shares=int(held)))
    if e.ex_date in ratios.index:
        ratios.at[e.ex_date, e.code] += (e.bonus_ratio + e.it_ratio) / 10
    actual = shares[(shares.code == e.code) & (shares.record_date == e.record_date) & (shares.kind == "record")]
    from fractions import Fraction
    bonus = int(held * Fraction(str(e.bonus_ratio)) / 10)
    quantity = int(held * (Fraction(str(e.bonus_ratio)) + Fraction(str(e.it_ratio))) / 10)
    assert actual.shares.sum() == quantity and actual.bonus_shares.sum() == bonus
    if quantity and e.ex_date in daily.index:
        share_movements[e.ex_date].append((e.code, "accrue", quantity))
        next_index = daily.index.get_loc(e.ex_date) + 1
        if e.listing_date in daily.index:
            share_movements[e.listing_date].append((e.code, "list", quantity))
        elif e.listing_date is None and next_index < len(daily):
            share_movements[daily.index[next_index]].append((e.code, "list", quantity))
    if bonus:
        entitlements[e.record_date].append((e.code, e.ex_date, e.ex_date, bonus / held))
pd.DataFrame(action_inputs).to_csv(OUTPUT / "action_inputs.csv", index=False)

delta = paid.copy()
locked_delta = paid.copy()
flow = paid.copy()
tax_paid = paid.copy()
tax_open = paid.copy()
lots = defaultdict(list)
pending = []
independent_tax = []
last_mark = pd.Series(0., index=codes)
marks = paid.copy()

def rate(acquired, date):
    return .2 if date <= acquired + pd.DateOffset(months=1) else .1

for day in daily.index:
    date = pd.Timestamp(day)
    for code, kind, quantity in share_movements[day]:
        if kind == "list":
            delta.at[day, code] += quantity
            locked_delta.at[day, code] -= quantity
            lots[code].append([date, quantity, []])
        elif kind == "accrue":
            locked_delta.at[day, code] += quantity
    net = defaultdict(int)
    for t in trades[trades.date == day].itertuples():
        raw = market["open_raw"].at[date, t.code]
        assert t.price == raw
        notional = raw * t.shares
        fees = [5, notional * .0005 * (t.side == "sell"), notional * .00001, notional * .0005]
        signed_qty = t.shares if t.side == "buy" else -t.shares
        amount = -signed_qty * raw - sum(fees)
        np.testing.assert_allclose([t.notional, t.commission, t.stamp_duty, t.transfer_fee, t.slippage, t.fee, t.cash_change],
                                   [notional, *fees, sum(fees), amount], rtol=0, atol=atol)
        delta.at[day, t.code] += signed_qty
        flow.at[day, t.code] += amount
        net[t.code] += signed_qty
    for code, qty in net.items():
        if qty > 0:
            lots[code].append([date, qty, []])
        elif qty < 0:
            left = -qty
            for lot in lots[code]:
                acquired, n, claims = lot
                used = min(left, n)
                if used:
                    for ex, pay, value in claims:
                        amount = used * value * rate(acquired, date)
                        pending.append((code, max(pay, day), amount))
                        independent_tax.append(amount)
                    lot[1] -= used
                    left -= used
                if left == 0:
                    break
            assert left == 0
    for code, ex, pay, value in entitlements[day]:
        for lot in lots[code]:
            if lot[1]:
                lot[2].append((ex, pay, value))
    for code, due, amount in pending:
        if due <= day:
            tax_paid.at[day, code] += amount
        else:
            tax_open.at[day, code] += amount
    pending = [item for item in pending if item[1] > day]
    for code, blocks in lots.items():
        tax_open.at[day, code] += sum(n * value * rate(acquired, date)
            for acquired, n, claims in blocks for ex, _, value in claims if ex <= day)
    raw_mark = market["close_raw"].loc[date, codes]
    valid = raw_mark.gt(0) & market["volume"].loc[date, codes].gt(0)
    last_mark = raw_mark.where(valid, (last_mark - known_cash.loc[day]).clip(lower=0) / (1 + ratios.loc[day]))
    marks.loc[day] = last_mark

held = delta.cumsum()
locked = locked_delta.cumsum()
np.testing.assert_array_equal(held, positions.reindex(columns=codes, fill_value=0))
value = (held + locked) * marks
rec = (earned - paid).cumsum()
cash = CONFIG.initial_cash + (flow + paid - tax_paid).sum(axis=1).cumsum()
nav = cash + value.sum(axis=1) + rec.sum(axis=1) - tax_open.sum(axis=1)
independent = pd.DataFrame(dict(nav=nav, cash=cash, market_value=value.sum(axis=1),
    receivable=rec.sum(axis=1), dividend_cash=paid.sum(axis=1), tax_liability=tax_open.sum(axis=1),
    tax_paid=tax_paid.sum(axis=1), stock_receivable=(locked * marks).sum(axis=1)))
np.testing.assert_allclose(daily[independent.columns], independent, rtol=0, atol=atol)
np.testing.assert_allclose(div.groupby("kind").amount.sum().reindex(["accrue", "pay"]),
                           [earned.to_numpy().sum(), paid.to_numpy().sum()], rtol=0, atol=atol)
np.testing.assert_allclose(sorted(independent_tax), sorted(tax.tax), rtol=0, atol=atol)
independent.to_csv(OUTPUT / "independent_daily.csv")
series_pnl = (flow + paid - tax_paid).cumsum() + value + rec - tax_open
stock = pd.DataFrame(dict(trade_cash=flow.sum(), fees=trades.groupby("code").fee.sum(),
    dividend_cash=paid.sum(), dividend_receivable=rec.iloc[-1], tax_paid=tax_paid.sum(),
    tax_liability=tax_open.iloc[-1], terminal_value=value.iloc[-1], net_pnl=series_pnl.iloc[-1]))
stock = stock.sort_values("net_pnl", ascending=False)
stock.to_csv(OUTPUT / "stock_pnl.csv", index_label="code")
published = pd.read_csv(HERE / "cash_starts_peer_diffusion.csv").query("start == @FIRST and end == @LAST").iloc[0]
np.testing.assert_allclose([nav.iloc[-1], trades.fee.sum(), len(trades), result["metrics"]["max_drawdown"]],
                           [published.terminal_nav, published.fees, published.trades, published.drawdown], rtol=0, atol=atol)
np.testing.assert_allclose(stock.net_pnl.sum(), nav.iloc[-1] - CONFIG.initial_cash, rtol=0, atol=atol)
trough = (nav / nav.cummax()).idxmin()
peak = nav.loc[:trough].idxmax()
unresolved = result["unresolved_actions"].copy()
if not unresolved.empty:
    unresolved["prior_value"] = [row.shares * marks.iloc[marks.index.get_loc(row.date) - 1].at[row.code]
                                 for row in unresolved.itertuples()]
    unresolved["day_pnl"] = [series_pnl[row.code].diff().at[row.date] for row in unresolved.itertuples()]
    unresolved.to_csv(OUTPUT / "unresolved_actions.csv", index=False)
top_orders = [trades.loc[trades[trades.code == code].notional.idxmax()].to_dict() for code in stock.index[:2]]
summary = {**result["metrics"], "terminal_nav": float(nav.iloc[-1]), "trades": len(trades),
    "net_pnl": float(stock.net_pnl.sum()), "costs": trades[["fee", "commission", "slippage",
    "stamp_duty", "transfer_fee"]].sum().to_dict(), "peak": peak, "trough": trough,
    "top_orders": top_orders, "max_nav_error": float((nav - daily.nav).abs().max()),
    "minimum_cash": float(cash.min())}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(stock.head(10).to_string())
print(stock.tail(5).to_string())
print(daily.iloc[-1].to_string())
print(f"Unresolved flags: {len(unresolved)}")


