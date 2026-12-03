"""Independently audit round 18 accounts and break down portfolio P&L."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INITIAL = 20_000
POOL_SIZE = 10
CENT_HALF = .005
KEY = ["year", "rule", "model"]
SLIPPAGE = {"atr2": .0005, "fixed": .0005, "stress": .001}
TRIP_FIELDS = ["code", "entry", "exit", "buy_price", "sell_price", "buy_shares",
               "sell_shares", "costs", "dividend", "tax", "net_pnl"]


def require(condition, context):
    if not condition:
        raise ValueError(context)


def audit_stock(book, group, code):
    cash, shares = float(INITIAL), 0
    slip = SLIPPAGE[group[1]]
    trips = []
    require(book.date.is_monotonic_increasing and book.date.is_unique,
            f"{group} {code}: dates must be unique and increasing")
    for row in book.itertuples():
        context = f"{group} {code} {row.date.date()}"
        qty = row.order
        require(qty == int(qty) and row.share_credit == int(row.share_credit),
                f"{context}: noninteger order or share credit")
        available = shares + row.share_credit
        require(row.share_credit >= 0 and (shares > 0 or row.share_credit == row.dividend == 0),
                f"{context}: corporate action has no prior inventory or invalid credit")
        require(row.costs >= 0 and row.tax >= 0 and row.dividend >= 0,
                f"{context}: negative cash adjustment")
        if qty > 0:
            minimum = 200 if code.startswith("688") else 100
            require(shares == 0 and qty >= minimum and qty % 100 == 0,
                    f"{context}: invalid buy lot or prior position")
            require(row.tradable and 0 < row.opening < row.prior_ref and 0 < row.fill < row.prior_ref,
                    f"{context}: buy violates tradability or low-open entry")
            entry, entry_cash = row, cash
            trip_costs, trip_dividend, trip_tax = 0., 0., 0.
        if qty < 0:
            require(shares > 0 and qty == -available and row.tradable and row.fill > 0,
                    f"{context}: sell violates settlement, tradability, or full exit")
            require(row.date > entry.date, f"{context}: sell violates T+1")
        expected_costs = 0.
        if qty:
            stamp_duty = .0005 if qty < 0 else 0.
            expected_costs = 5 + abs(qty) * row.fill * (slip + .00001 + stamp_duty)
        require(abs(row.costs - expected_costs) <= CENT_HALF, f"{context}: incorrect execution costs")
        cash += row.dividend - row.tax - row.costs
        if qty:
            cash -= qty * row.fill
            trip_costs += row.costs
        if qty or shares:
            trip_dividend += row.dividend
            trip_tax += row.tax
        expected_tax = 0.
        if qty < 0:
            within_month = row.date <= entry.date + pd.DateOffset(months=1)
            within_year = row.date <= entry.date + pd.DateOffset(years=1)
            expected_tax = trip_dividend * (.2 * within_month + .1 * (within_year and not within_month))
        require(abs(row.tax - expected_tax) <= CENT_HALF, f"{context}: incorrect dividend tax")
        shares = available + qty
        require(cash >= -CENT_HALF and shares == row.shares and row.close > 0
                and abs(cash - row.cash) <= CENT_HALF
                and abs(cash + shares * row.close - row.nav) <= CENT_HALF,
                f"{context}: cash, shares or NAV mismatch")
        if qty < 0:
            trips.append(dict(code=code, entry=entry.date, exit=row.date, buy_price=entry.fill,
                              sell_price=row.fill, buy_shares=entry.order, sell_shares=-qty,
                              costs=trip_costs, dividend=trip_dividend, tax=trip_tax,
                              net_pnl=cash - entry_cash))

    pnl = row.nav - INITIAL
    realized = sum(trip["net_pnl"] for trip in trips)
    held_pnl = cash + shares * row.close - entry_cash if shares else 0.
    require(abs(realized + held_pnl - pnl) <= CENT_HALF, f"{group} {code}: trade P&L mismatch")
    summary = dict(code=code, net_pnl=pnl, realized_pnl=realized, open_trade_pnl=held_pnl,
                   traded=bool(book.order.ne(0).any()), tradable=bool(book.tradable.any()),
                   completed_trades=len(trips), holding_days=int(book.shares.gt(0).sum()),
                   end_shares=int(shares), end_cash=cash, end_stock_value=shares * row.close,
                   end_nav=row.nav, costs=book.costs.sum(), tax=book.tax.sum(),
                   dividend=book.dividend.sum())
    return summary, trips


def audit_group(group, book, start, end):
    stock_rows, trade_rows = [], []
    codes = book.code.unique()
    year = group[0]
    first = max(start, pd.Timestamp(year, 1, 1))
    last = min(end, pd.Timestamp(year, 12, 31))
    require(book.date.between(first, last).all(), f"{group}: rows outside the declared interval")
    require(len(codes) == POOL_SIZE, f"{group}: expected {POOL_SIZE} stocks")
    for code, stock_book in book.groupby("code"):
        stock, trips = audit_stock(stock_book, group, code)
        stock_rows.append(stock)
        trade_rows.extend(trips)
    stocks = pd.DataFrame(stock_rows)
    trips = pd.DataFrame(trade_rows, columns=TRIP_FIELDS)
    daily = book.pivot(index="date", columns="code", values="nav").sort_index()
    require(not daily.isna().any().any(), f"{group}: missing daily subaccount valuations")
    totals = daily.sum(axis=1)
    initial = POOL_SIZE * INITIAL

    month_end = daily.groupby(daily.index.to_period("M")).last()
    month_start = month_end.shift(fill_value=INITIAL)
    month_pnl = month_end - month_start
    full = (month_end.index.start_time >= first) & (month_end.index.end_time.normalize() <= last)
    monthly = pd.DataFrame(dict(month=month_end.index.astype(str), full_month=full,
                                start_nav=month_start.sum(axis=1).to_numpy(),
                                end_nav=month_end.sum(axis=1).to_numpy(),
                                net_pnl=month_pnl.sum(axis=1).to_numpy()))
    monthly["return_pct"] = 100 * monthly.net_pnl / monthly.start_nav
    monthly_stocks = pd.concat(
        {"start_nav": month_start.stack(), "end_nav": month_end.stack(), "net_pnl": month_pnl.stack()},
        axis=1,
    ).rename_axis(["month", "code"]).reset_index()
    monthly_stocks["month"] = monthly_stocks.month.astype(str)
    monthly_stocks["full_month"] = monthly_stocks.month.map(monthly.set_index("month").full_month)
    monthly_stocks["return_pct"] = 100 * monthly_stocks.net_pnl / monthly_stocks.start_nav

    pnl = totals.iloc[-1] - initial
    np.testing.assert_allclose(month_pnl.sum().reindex(stocks.code), stocks.net_pnl, rtol=0, atol=CENT_HALF)
    np.testing.assert_allclose([monthly.net_pnl.sum(), stocks.net_pnl.sum(),
                                stocks.realized_pnl.sum() + stocks.open_trade_pnl.sum()],
                               pnl, rtol=0, atol=CENT_HALF)
    largest = stocks.loc[stocks.net_pnl.idxmax()]
    largest_trade = trips.reindex([0]) if trips.empty else trips.nlargest(1, "net_pnl")
    largest_trade = largest_trade.iloc[0]
    tradable = int(stocks.tradable.sum())
    prior_peak = totals.cummax().clip(lower=initial)
    without_largest = daily.drop(columns=largest.code).sum(axis=1) + INITIAL
    positive_months = monthly.net_pnl.gt(0)
    positive_stocks = int(stocks.net_pnl.gt(0).sum())
    summary = dict(
        start=first.date(), end=last.date(), first_row=daily.index[0].date(), last_row=daily.index[-1].date(),
        days=len(daily), verified_rows=len(book), fills=int(book.order.ne(0).sum()),
        initial=initial, end_nav=totals.iloc[-1], net_pnl=pnl, return_pct=100 * pnl / initial,
        max_drawdown_pct=100 * (1 - totals / prior_peak).max(),
        realized_pnl=stocks.realized_pnl.sum(), open_trade_pnl=stocks.open_trade_pnl.sum(),
        tradable_stocks=tradable, positive_stocks=positive_stocks,
        positive_share_of_tradable=positive_stocks / tradable if tradable else np.nan,
        traded_stocks=int(stocks.traded.sum()), traded_share_of_pool=stocks.traded.mean(),
        traded_share_of_tradable=stocks.traded.sum() / tradable if tradable else np.nan,
        median_stock_pnl=stocks.net_pnl.median(), max_stock_code=largest.code,
        max_stock_pnl=largest.net_pnl, max_stock_share_of_net_pnl=largest.net_pnl / pnl if pnl > 0 else np.nan,
        completed_trades=len(trips), max_completed_trade_code=largest_trade.code,
        max_completed_trade_entry=largest_trade.entry, max_completed_trade_exit=largest_trade.exit,
        max_completed_trade_pnl=largest_trade.net_pnl,
        max_completed_trade_share_of_net_pnl=largest_trade.net_pnl / pnl if pnl > 0 else np.nan,
        excluded_stock_cash=INITIAL, remaining_nine_pnl=without_largest.iloc[-1] - initial,
        return_without_max_stock_pct=100 * (without_largest.iloc[-1] - initial) / initial,
        holding_days=int(book.groupby("date").shares.sum().gt(0).sum()),
        holding_stock_days=int(stocks.holding_days.sum()),
        full_months=int(full.sum()), positive_full_months=int((positive_months & full).sum()),
        partial_months=int((~full).sum()), positive_partial_months=int((positive_months & ~full).sum()),
        end_inventory_stocks=int(stocks.end_shares.gt(0).sum()),
        end_stock_value=stocks.end_stock_value.sum(), end_cash=stocks.end_cash.sum(),
        costs=stocks.costs.sum(), tax=stocks.tax.sum(), dividend=stocks.dividend.sum(),
    )
    return pd.DataFrame([summary]), stocks, trips, monthly, monthly_stocks


def audit_sources(split, accounts, start, end):
    for code, stock in accounts.groupby("code"):
        source = pd.read_csv(HERE / "data" / split / f"{code}.csv", parse_dates=["date"])
        source = source[source.date.between(start, end)].set_index("date")
        for group, book in stock.groupby(KEY):
            year = group[0]
            prices = source[source.index.year == year]
            label = f"{group} {code}"
            require(pd.DatetimeIndex(book.date).equals(prices.index), f"{label}: market panel dates differ")
            pairs = [("opening", "open"), ("prior_ref", "prev_close"), ("close", "close"),
                     ("tradable", "tradable")]
            for reported, market in pairs:
                np.testing.assert_allclose(book[reported], prices[market], rtol=0, atol=1e-9,
                                           err_msg=f"{label}: market {market} differs")
            traded = book.order.ne(0).to_numpy()
            np.testing.assert_allclose(book.fill[traded], prices.fill[traded], rtol=0, atol=1e-9,
                                       err_msg=f"{label}: reported fill differs from the price panel")
            buys = prices[book.order.gt(0).to_numpy()]
            require((buys.confirm.gt(buys.open) & buys.fill.lt(buys.limit_up) & buys.volume.gt(0)).all(),
                    f"{label}: buy violates 10:00 confirmation or fill condition")
            sells = prices[book.order.lt(0).to_numpy()]
            require((sells.fill.gt(sells.limit_down) & sells.volume.gt(0)).all(),
                    f"{label}: sell violates fill condition")
            prior_shares = book.shares.shift(fill_value=0).to_numpy()
            np.testing.assert_allclose(book.dividend, prior_shares * prices.cash_dividend_per_share,
                                       rtol=0, atol=CENT_HALF, err_msg=f"{label}: incorrect dividend credit")
            expected_credit = (prior_shares * (prices.share_multiplier - 1)).round()
            np.testing.assert_array_equal(book.share_credit, expected_credit,
                                          err_msg=f"{label}: incorrect share credit")


def run(split, start, end):
    directory = HERE / split
    accounts = pd.read_csv(directory / "accounts.csv", dtype={"code": str, "tradable": bool},
                           parse_dates=["date"])
    require(not accounts.empty, f"{split}: no valuations")
    require(start <= end, "start date is later than end date")
    output_names = ["audit_summary", "audit_stocks", "audit_round_trips",
                    "audit_months", "audit_stock_months"]
    outputs = {name: [] for name in output_names}
    expected_codes = set(json.loads((HERE / "design.json").read_bytes())["stocks"])
    expected_groups = {(year, rule, f"{year}_{rule}") for year in range(start.year, end.year + 1)
                       for rule in SLIPPAGE}
    require(set(accounts[KEY].itertuples(index=False, name=None)) == expected_groups,
            f"{split}: unexpected year, rule or model")
    audit_sources(split, accounts, start, end)
    for group, book in accounts.groupby(KEY):
        require(set(book.code) == expected_codes, f"{group}: stock pool differs across accounts")
        for name, result in zip(output_names, audit_group(group, book, start, end)):
            for key, value in reversed(list(zip(KEY, group))):
                result.insert(0, key, value)
            outputs[name].append(result)
    for name, results in outputs.items():
        populated = [result for result in results if not result.empty]
        combined = pd.concat(populated, ignore_index=True) if populated else results[0]
        combined.to_csv(directory / f"{name}.csv", index=False)
    print(f"{len(accounts)} daily valuations and {accounts.order.ne(0).sum()} fills verified for {split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--start", type=pd.Timestamp, required=True)
    parser.add_argument("--end", type=pd.Timestamp, required=True)
    args = parser.parse_args()
    run(args.split, args.start, args.end)
