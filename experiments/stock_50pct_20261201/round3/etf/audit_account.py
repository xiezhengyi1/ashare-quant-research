"""Independently reconcile exported ETF accounts from their raw input snapshot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd


INITIAL = 200_000
SCENARIOS = ["benchmark", *(f"phase{i}" for i in range(5)),
             "phase0_cost", "phase0_delay", "phase0_cost_delay"]


def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7, err_msg=str(label))


def index_events(records, key):
    indexed = defaultdict(list)
    for event in records:
        indexed[pd.Timestamp(event[key])].append(event)
    return indexed


def audit(directory, scenario, bars, events, split_records, start, end):
    daily = pd.read_csv(directory / f"{scenario}_daily.csv", parse_dates=[0], index_col=0)
    positions = pd.read_csv(directory / f"{scenario}_positions.csv", parse_dates=[0], index_col=0)
    trades = pd.read_csv(directory / f"{scenario}_trades.csv", parse_dates=["date"])
    days = bars.index[(bars.index >= start) & (bars.index <= end)]
    assert daily.index.equals(days) and positions.index.equals(days), scenario
    assert days[0] == start and days[-1] == end, scenario
    assert trades.date.is_monotonic_increasing and trades.date.isin(days).all(), scenario

    codes = positions.columns
    assert set(codes) == set(bars["open"].columns), scenario
    prior_day = bars.index[bars.index.get_loc(days[0]) - 1]
    sessions = days.insert(0, prior_day)
    events = [event for event in events if pd.Timestamp(event["record_date"]) in sessions]
    records, ex_dates, payment_dates = (index_events(events, field) for field in
                                        ("record_date", "ex_date", "payment_date"))
    splits = index_events(split_records, "date")
    by_trade_date = {day: group for day, group in trades.groupby("date", sort=False)}
    assert not trades.duplicated(["date", "code"]).any(), scenario
    commission, slip = (10, .001) if "_cost" in scenario else (5, .0005)

    quantities = dict.fromkeys(codes, 0)
    cash = INITIAL
    rights, outstanding = {}, {}
    journal, net_values = [], [INITIAL]
    dividend_totals = dict.fromkeys(("record", "accrue", "pay"), 0.0)
    marks = bars.loc[prior_day, "close"].to_dict()

    def record(date):
        for event in records[date]:
            key = (event["code"], event["record_date"], event["ex_date"], event["payment_date"])
            rights[key] = quantities[event["code"]] * event["per_share"]
            post(date, event["code"], "record", rights[key])

    def post(date, code, kind, amount):
        journal.append((date, code, kind, amount))
        dividend_totals[kind] += amount

    record(prior_day)
    total_fee = 0.0
    previous = prior_day
    for day in days:
        credit = 0.0
        cash_per_share = defaultdict(float)
        for event in ex_dates[day]:
            key = (event["code"], event["record_date"], event["ex_date"], event["payment_date"])
            outstanding[key] = rights[key]
            cash_per_share[event["code"]] += event["per_share"]
            post(day, event["code"], "accrue", rights[key])
        for event in payment_dates[day]:
            key = (event["code"], event["record_date"], event["ex_date"], event["payment_date"])
            amount = outstanding.pop(key)
            credit += amount
            post(day, event["code"], "pay", amount)
        cash += credit

        ratios = {event["code"]: event["ratio"] for event in splits[day]}
        for code in codes:
            ratio = ratios.get(code, 1)
            quantities[code] *= ratio
            marks[code] /= ratio

        if day in by_trade_date:
            batch = by_trade_date[day]
            assert batch.shares.gt(0).is_monotonic_increasing, (scenario, day, "sell before buy")
            for trade in batch.itertuples(index=False):
                code, quantity = trade.code, int(trade.shares)
                label = scenario, day, code
                assert quantity and quantity == trade.shares and quantity % 100 == 0, label
                assert bars.at[day, ("volume", code)] > 0, label
                price = bars.at[day, ("open", code)]
                close(trade.price, price, (*label, "opening price"))
                previous_volume = bars.at[previous, ("volume", code)]
                capacity = np.floor(previous_volume * ratios.get(code, 1) * .001 / 100) * 100
                assert abs(quantity) <= capacity, (*label, "liquidity cap")
                reference = marks[code] - cash_per_share[code]
                upper = np.floor(reference * 1.1 * 1000 + .5) / 1000
                lower = np.floor(reference * .9 * 1000 + .5) / 1000
                assert (price < upper - 1e-7 if quantity > 0 else price > lower + 1e-7), (*label, "limit")
                fee = commission + abs(quantity) * price * slip
                change = -quantity * price - fee
                close([trade.fee, trade.cash_change], [fee, change], (*label, "fee and cash change"))
                total_fee += fee
                cash += change
                quantities[code] += quantity
                assert cash >= -1e-8 and quantities[code] >= 0, (*label, "cash-only and long-only")

        record(day)
        for code in codes:
            mark = bars.at[day, ("close", code)]
            if np.isfinite(mark):
                marks[code] = mark
        value = sum(quantity * marks[code] for code, quantity in quantities.items() if quantity)
        receivable = sum(outstanding.values())
        nav = cash + receivable + value
        close(positions.loc[day, codes], list(quantities.values()), (scenario, day, "positions"))
        fields = ["cash", "dividend_cash", "receivable", "nav", "exposure"]
        close(daily.loc[day, fields], [cash, credit, receivable, nav, value / nav], (scenario, day, "daily"))
        net_values.append(nav)
        previous = day

    journal_file = directory / f"{scenario}_dividends.csv"
    if journal:
        logged = pd.read_csv(journal_file, parse_dates=["date"])
        expected = pd.DataFrame(journal, columns=["date", "code", "kind", "amount"])
        pd.testing.assert_frame_equal(logged, expected, check_dtype=False, rtol=0, atol=1e-7)
    else:
        assert not journal_file.read_text(encoding="utf-8-sig").strip(), (scenario, "unexpected dividend entries")
    path = np.asarray(net_values)
    return dict(scenario=scenario, start=str(days[0].date()), end=str(days[-1].date()),
                sessions=len(days), initial_cash=INITIAL, ending_cash=cash,
                ending_receivable=receivable, terminal_nav=nav, net_return=nav / INITIAL - 1,
                max_drawdown=(path / np.maximum.accumulate(path) - 1).min(),
                trades=len(trades), total_fee=total_fee, dividend_totals=dividend_totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="holdout ledger directory with inputs/")
    parser.add_argument("--start", type=pd.Timestamp, required=True)
    parser.add_argument("--end", type=pd.Timestamp, required=True)
    args = parser.parse_args()
    inputs = args.directory / "inputs"
    prices = pd.read_csv(inputs / "prices.csv", parse_dates=["date"], date_format="%Y%m%d")
    bars = prices.pivot(index="date", columns="code", values=["open", "close", "volume"])
    distributions = json.loads((inputs / "distributions.json").read_text(encoding="utf-8"))
    splits = json.loads((inputs / "splits.json").read_text(encoding="utf-8"))
    accounts = [audit(args.directory, s, bars, distributions, splits, args.start, args.end) for s in SCENARIOS]
    summary = pd.read_csv(args.directory / "summary.csv").set_index("scenario")
    benchmark = accounts[0]
    assert set(summary.index) == set(SCENARIOS[1:])
    for account in accounts[1:]:
        scenario = account["scenario"]
        fields = ["net_return", "max_drawdown", "trades", "total_fee"]
        close(summary.loc[scenario, fields].astype(float), [account[field] for field in fields], scenario)
        close(summary.at[scenario, "benchmark_return"], benchmark["net_return"], (scenario, "benchmark"))
    print(json.dumps(accounts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
