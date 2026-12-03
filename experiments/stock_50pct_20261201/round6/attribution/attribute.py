"""Rebuild the three neighboring 2025 accounts and reconcile attribution to each NAV."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stock_50pct_20261201.round5.cash_starts import (
    BASE, CONFIG, HERE, STUDY, TRAIN, CashDistribution, prepare, read_events, run_share_portfolio,
)

NAME = "peer_diffusion"
OUTPUT = Path(__file__).resolve().parent
scores = pd.read_pickle(BASE / "diffusion/scores.pkl")[[NAME]].assign(fold="window").sort_index()
market, _ = prepare(TRAIN, "2025-12-31")
market["eligible"] &= scores[NAME].unstack().notna().reindex_like(market["eligible"]).eq(True)
fields = [market[k] for k in ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")]
all_events, all_share_events = read_events(STUDY / "round2/data/dividends_2024_2025.csv", fields[4].columns)
all_events.extend([CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
               CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019)])


def reconcile(FIRST, LAST):
    output = OUTPUT / FIRST
    output.mkdir(exist_ok=True)
    events = [e for e in all_events if FIRST <= e.record_date <= LAST]
    share_events = [e for e in all_share_events if FIRST <= e.record_date <= LAST]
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
        result[key].to_csv(output / f"{key}.csv", index=key == "daily")
    positions.to_csv(output / "positions.csv")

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
    pd.DataFrame(action_inputs).to_csv(output / "action_inputs.csv", index=False)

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
        raw_mark = market["close_raw"].loc[date, codes].round(2)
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
    np.testing.assert_allclose(sorted(x for x in independent_tax if x), sorted(tax.loc[tax.tax.ne(0), "tax"]),
                               rtol=0, atol=atol)
    independent.to_csv(output / "independent_daily.csv")
    series_pnl = (flow + paid - tax_paid).cumsum() + value + rec - tax_open
    stock = pd.DataFrame(dict(trade_cash=flow.sum(), fees=trades.groupby("code").fee.sum(),
        dividend_cash=paid.sum(), dividend_receivable=rec.iloc[-1], tax_paid=tax_paid.sum(),
        tax_liability=tax_open.iloc[-1], terminal_value=value.iloc[-1], net_pnl=series_pnl.iloc[-1]))
    stock = stock.sort_values("net_pnl", ascending=False)
    stock.to_csv(output / "stock_pnl.csv", index_label="code")
    published = pd.read_csv(HERE / "cash_starts_peer_diffusion.csv").query("start == @FIRST and end == @LAST").iloc[0]
    np.testing.assert_allclose([nav.iloc[-1], trades.fee.sum(), len(trades), result["metrics"]["max_drawdown"]],
                               [published.terminal_nav, published.fees, published.trades, published.drawdown], rtol=0, atol=atol)
    np.testing.assert_allclose(stock.net_pnl.sum(), nav.iloc[-1] - CONFIG.initial_cash, rtol=0, atol=atol)
    series_pnl.to_csv(output / "cumulative_pnl.csv", index_label="date")
    value.to_csv(output / "position_value.csv", index_label="date")
    return dict(nav=nav, pnl=series_pnl, value=value, trades=trades,
                net_assets=value + rec - tax_open, net_flows=(flow + paid - tax_paid).cumsum(),
                unresolved=result["unresolved_actions"])


STARTS = ("2025-01-21", "2025-01-22", "2025-01-23")
PEAK = STARTS[1]
COMMON_FIRST, COMMON_LAST = "2025-01-23", "2025-12-16"
PRE_COMMON = "2025-01-22"


def main():
    published = pd.read_csv(HERE / "cash_starts_peer_diffusion.csv").set_index("start")
    accounts = {start: reconcile(start, published.at[start, "end"]) for start in STARTS}
    original = pd.read_csv(HERE / "training_audit/daily.csv", index_col="date")
    np.testing.assert_allclose(accounts[PEAK]["nav"], original.nav, rtol=0, atol=1e-7)
    original_orders = pd.read_csv(HERE / "training_audit/trades.csv")
    pd.testing.assert_frame_equal(accounts[PEAK]["trades"], original_orders)

    dates = pd.Index(sorted(set().union(*(account["nav"].index for account in accounts.values()))), name="date")
    latest = dates[-1]
    securities = sorted(set().union(*(account["pnl"].columns for account in accounts.values())))
    pnl = {start: account["pnl"].reindex(columns=securities, fill_value=0.).reindex(dates).ffill().fillna(0.)
           for start, account in accounts.items()}
    sections = {"entrance": dates[dates < COMMON_FIRST], "common": dates[(dates >= COMMON_FIRST) & (dates <= COMMON_LAST)],
                "tail": dates[dates > COMMON_LAST]}
    changes = {start: frame.diff().fillna(frame.iloc[0]) for start, frame in pnl.items()}
    windows = {}
    total = {}
    for start, account in accounts.items():
        cumulative = pnl[start].sum(axis=1)
        np.testing.assert_allclose(cumulative.loc[account["nav"].index] + CONFIG.initial_cash, account["nav"],
                                   rtol=0, atol=1e-7)
        windows[start] = {key: changes[start].loc[days].to_numpy().sum() for key, days in sections.items()}
        pre_nav = CONFIG.initial_cash + cumulative.at[PRE_COMMON]
        common_nav = CONFIG.initial_cash + cumulative.at[COMMON_LAST]
        total[start] = {**windows[start], "prior_nav": pre_nav, "common_end_nav": common_nav,
                        "common_return": common_nav / pre_nav - 1, "full_pnl": cumulative.at[latest],
                        "full_return": cumulative.at[latest] / CONFIG.initial_cash,
                        "terminal_nav": CONFIG.initial_cash + cumulative.at[latest],
                        "unresolved": len(account["unresolved"])}
        np.testing.assert_allclose(sum(windows[start].values()), cumulative.at[latest], rtol=0, atol=1e-7)
    summary = pd.DataFrame(total).T
    summary.to_csv(OUTPUT / "windows.csv", index_label="start")
    daily = pd.DataFrame({start: change.sum(axis=1) for start, change in changes.items()})
    for start in (STARTS[0], STARTS[2]):
        comparison = changes[PEAK] - changes[start]
        daily[f"peak_minus_{start}"] = comparison.sum(axis=1)
        stock = pd.DataFrame({key: comparison.loc[days].sum(axis=0) for key, days in sections.items()})
        stock["total_gap"] = comparison.sum(axis=0)
        for window in (PEAK, start):
            stock[f"net_pnl_{window}"] = pnl[window].loc[latest]
            stock[f"common_{window}"] = changes[window].loc[sections["common"]].sum(axis=0)
            boundaries = {key: accounts[window][key].reindex(index=[PRE_COMMON, COMMON_LAST],
                          columns=securities).fillna(0.) for key in ("net_assets", "net_flows", "value")}
            for name in ("net_assets", "value"):
                stock[f"prior_{name}_{window}"] = boundaries[name].loc[PRE_COMMON]
                stock[f"common_end_{name}_{window}"] = boundaries[name].loc[COMMON_LAST]
            stock[f"common_net_cash_flow_{window}"] = boundaries["net_flows"].diff().iloc[-1]
            np.testing.assert_allclose(stock[f"common_{window}"],
                stock[f"common_net_cash_flow_{window}"] + boundaries["net_assets"].diff().iloc[-1],
                rtol=0, atol=1e-7)
        ranked = stock.loc[stock.total_gap.abs().sort_values(ascending=False).index]
        expected = summary.loc[PEAK, "full_pnl"] - summary.loc[start, "full_pnl"]
        np.testing.assert_allclose(ranked.total_gap.sum(), expected, rtol=0, atol=1e-7)
        ranked.to_csv(OUTPUT / f"stock_gap_{start}.csv", index_label="code")
        a, b = (accounts[window] for window in (PEAK, start))
        overlap = []
        for day in sections["common"][:20]:
            v1, v2 = (x["value"].loc[day].reindex(securities, fill_value=0.) for x in (a, b))
            both = (v1.gt(0) & v2.gt(0))
            either = (v1.gt(0) | v2.gt(0))
            overlap.append(dict(date=day, peak_count=int(v1.gt(0).sum()), neighbor_count=int(v2.gt(0).sum()),
                                intersection=int(both.sum()), union=int(either.sum()),
                                jaccard=both.sum() / either.sum(),
                                overlap_pct_initial_cash=np.minimum(v1, v2).sum() / CONFIG.initial_cash,
                                overlap_pct_nav=np.minimum(v1 / a["nav"].at[day], v2 / b["nav"].at[day]).sum(),
                                shared_codes=" ".join(v1.index[both]),
                                peak_only_codes=" ".join(v1.index[v1.gt(0) & ~both]),
                                neighbor_only_codes=" ".join(v2.index[v2.gt(0) & ~both])))
        pd.DataFrame(overlap).to_csv(OUTPUT / f"early_overlap_{start}.csv", index=False)
        top = ranked.index[:10]
        comparison[top].to_csv(OUTPUT / f"daily_top_gap_{start}.csv")
        comparison[top].groupby(comparison.index.str[:7]).sum().to_csv(OUTPUT / f"monthly_top_gap_{start}.csv")
        orders = pd.concat([accounts[window]["trades"].assign(start=window) for window in (PEAK, start)])
        orders[orders.code.isin(top)].sort_values(["code", "date", "start"]).to_csv(
            OUTPUT / f"orders_top_gap_{start}.csv", index=False)
        print(start, "\n", ranked.iloc[:8, :4].round(2).to_string())
    daily.to_csv(OUTPUT / "daily_pnl.csv")
    print(summary.round(6).to_string())
    print(daily.iloc[[0, 1, 2, -3, -2, -1]].round(2).to_string())


if __name__ == "__main__":
    main()


