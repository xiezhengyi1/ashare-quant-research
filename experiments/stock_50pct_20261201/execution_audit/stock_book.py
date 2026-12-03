"""Cash-only A-share training ledger for verified cash-dividend-only windows.

Derived from quantlab.core.raw_stock_backtest. Prices and volumes are raw;
one target row is observed after its close, then executed after ``lag`` sessions.
Daily limit rates must be supplied from point-in-time sources; use infinity
for an explicitly verified unlimited session and NaN to block an unknown one.
Splits, bonus shares, rights issues and reorganisations are not represented.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import DividendBook
from quantlab.core.stock_dividend_tax import StockDividendTax


@dataclass(frozen=True)
class StockConfig:
    initial_cash: float = 200_000.0
    lag: int = 1
    commission: float = 5.0
    slippage: float = 0.0005
    stamp_duty: float = 0.0005
    transfer_fee: float = 0.00001
    participation: float = 0.001
    max_weight: float = 1.0
    gross_limit: float = 1.0


def is_star(code):
    return code.upper().startswith("SH688") or code.upper().startswith("688") and code.upper().endswith(".SH")


def supported_stock(code):
    code = code.upper()
    if len(code) == 8 and code[:2] in ("SH", "SZ"):
        exchange, number = code[:2], code[2:]
    elif len(code) == 9 and code[6:] in (".SH", ".SZ"):
        exchange, number = code[7:], code[:6]
    else:
        return False
    return number.isdigit() and (exchange == "SH" and (number.startswith("60") or number.startswith("688"))
                                 or exchange == "SZ" and (number.startswith("00") or number.startswith("30")))


def components(notional, buy, config):
    return dict(commission=config.commission,
                stamp_duty=0.0 if buy else notional * config.stamp_duty,
                transfer_fee=notional * config.transfer_fee,
                slippage=notional * config.slippage)


def quantity_for(code, difference, held, capacity, buy, full_exit):
    maximum = min(int(np.floor(abs(difference))), int(capacity), 100_000 if is_star(code) else 1_000_000)
    if not buy:
        maximum = min(maximum, int(held))
    if is_star(code):
        if maximum >= 200 or (not buy and held < 200 and maximum == held and full_exit):
            return maximum
        return 0
    if not buy and full_exit and maximum == held:
        return maximum
    return maximum // 100 * 100


def run_stock_book(open_px, close_px, volume_shares, targets, limit_rates, events, config):
    dates, codes = close_px.index, list(close_px.columns)
    assert config.lag >= 1
    assert all(supported_stock(code) for code in codes)
    for frame in (open_px, volume_shares, targets, limit_rates):
        assert frame.index.equals(dates) and list(frame.columns) == codes
    assert all(pd.Timestamp(event.record_date) in dates for event in events)

    opens = open_px.to_numpy(float)
    volumes = volume_shares.to_numpy(float)
    plans = targets.to_numpy(float)
    limits = limit_rates.to_numpy(float)
    closes = close_px.to_numpy(float)
    payout = np.zeros_like(closes)
    for event in events:
        if pd.Timestamp(event.ex_date) in dates:
            payout[dates.get_loc(pd.Timestamp(event.ex_date)), codes.index(event.code)] += event.per_share
    marks = np.zeros_like(closes)
    previous_mark = np.zeros(len(codes))
    for i in range(len(dates)):
        previous_mark = np.where(np.isfinite(closes[i]) & (closes[i] > 0), closes[i],
                                 np.maximum(previous_mark - payout[i], 0.0))
        marks[i] = previous_mark

    book, tax = DividendBook(events), StockDividendTax()
    shares = np.zeros(len(codes), dtype=int)
    exit_requested = np.zeros(len(codes), dtype=bool)
    cash = float(config.initial_cash)
    daily, holdings, trades = [], [], []
    for i, date in enumerate(dates):
        day = str(date.date())
        opening_shares = shares.copy()
        credit = book.begin_session(day)
        tax_paid = tax.settle(day)
        cash += credit - tax_paid
        liability = tax.liquidation_liability(day)
        if i > 0:
            reference = marks[i - 1] - payout[i]
            has_open = np.isfinite(opens[i]) & (opens[i] > 0)
            valid = has_open & (reference > 0) & ~np.isnan(limits[i])
            execution_mark = np.where(has_open, opens[i], np.maximum(reference, 0.0))
            nav_open = cash + book.receivable + np.dot(shares, execution_mark) - liability
            values = shares * execution_mark
            t = i - config.lag
            scheduled = t >= 0 and np.isfinite(plans[t]).all()
            if scheduled:
                assert (plans[t] >= 0).all() and plans[t].sum() <= config.gross_limit + 1e-10
                exit_requested = plans[t] == 0
                desired = np.minimum(plans[t], config.max_weight) * nav_open
            else:
                desired = values.copy()
            desired[exit_requested] = 0.0
            upper = np.full(len(codes), np.inf)
            lower = np.full(len(codes), -np.inf)
            banded = np.isfinite(limits[i])
            upper[banded] = np.floor(reference[banded] * (1 + limits[i, banded]) * 100 + .5 + 1e-10) / 100
            lower[banded] = np.floor(reference[banded] * (1 - limits[i, banded]) * 100 + .5 + 1e-10) / 100
            capacity = np.floor(np.nan_to_num(volumes[i - 1], nan=0.0) * config.participation)
            for buy in (False, True):
                for j, code in enumerate(codes):
                    if not valid[j]:
                        continue
                    price = opens[i, j]
                    difference = desired[j] / price - shares[j]
                    if difference == 0 or (difference > 0) != buy:
                        continue
                    if buy and price >= upper[j] - 1e-7 or not buy and price <= lower[j] + 1e-7:
                        continue
                    full_exit = not buy and desired[j] == 0
                    quantity = quantity_for(code, difference, shares[j], capacity[j], buy, full_exit)
                    if buy:
                        current_value = np.dot(shares, execution_mark)
                        current_nav = cash + book.receivable + current_value - liability
                        variable = config.slippage + config.transfer_fee
                        available = (cash - liability - config.commission) / (price * (1 + variable))
                        single = (config.max_weight * (current_nav - config.commission) - shares[j] * price) / (price * (1 + config.max_weight * variable))
                        gross = (config.gross_limit * (current_nav - config.commission) - current_value) / (price * (1 + config.gross_limit * variable))
                        permitted = max(0, int(np.floor(min(available, single, gross))))
                        quantity = quantity_for(code, min(quantity, permitted), shares[j], capacity[j], True, False)
                    if quantity <= 0:
                        continue
                    notional = quantity * price
                    charges = components(notional, buy, config)
                    fee = sum(charges.values())
                    signed = quantity if buy else -quantity
                    cash_change = -signed * price - fee
                    cash += cash_change
                    shares[j] += signed
                    trades.append(dict(date=day, code=code, shares=signed, price=price,
                                       notional=notional, **charges, fee=fee, cash_change=cash_change))
            assert cash >= -1e-8 and (shares >= 0).all()
        for j, code in enumerate(codes):
            tax.change_at_close(day, code, int(shares[j] - opening_shares[j]))
        for number, event in enumerate(events):
            if event.record_date == day:
                tax.record_dividend(str(number), day, event.code, event.per_share, event.payment_date, event.ex_date)
        paid_at_close = tax.settle(day)
        cash -= paid_at_close
        tax_paid += paid_at_close
        liability = tax.liquidation_liability(day)
        assert cash >= -1e-8
        book.record_close(day, dict(zip(codes, shares)))
        value = np.dot(shares, marks[i])
        gross_nav = cash + book.receivable + value
        daily.append(dict(date=day, nav=gross_nav - liability, gross_nav=gross_nav,
                          cash=cash, receivable=book.receivable, dividend_cash=credit,
                          tax_liability=liability, tax_paid=tax_paid))
        holdings.append(shares.copy())
    return dict(daily=pd.DataFrame(daily).set_index("date"),
                positions=pd.DataFrame(holdings, index=dates, columns=codes),
                trades=pd.DataFrame(trades, columns=["date", "code", "shares", "price", "notional",
                    "commission", "stamp_duty", "transfer_fee", "slippage", "fee", "cash_change"]),
                dividends=pd.DataFrame(book.journal), tax_journal=pd.DataFrame(tax.journal),
                ledger_level="training_simulation_cash_dividends_only")
