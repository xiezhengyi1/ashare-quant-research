"""Independently reconstruct trades, share lots, cash and dividend tax."""

import numpy as np
import pandas as pd

from .stock_book import is_star


def audit_stock_book(result, open_px, close_px, volume_shares, targets, limit_rates, events, config):
    dates, codes = close_px.index, list(close_px.columns)
    trades = result["trades"]
    changes = pd.DataFrame(0, index=dates, columns=codes)
    flows = pd.Series(0.0, index=dates)
    marks = pd.DataFrame(0.0, index=dates, columns=codes)
    for i, date in enumerate(dates):
        prior = pd.Series(0.0, index=codes) if i == 0 else marks.iloc[i - 1].copy()
        for event in events:
            if event.ex_date == str(date.date()):
                prior[event.code] = max(0.0, prior[event.code] - event.per_share)
        marks.iloc[i] = close_px.iloc[i].where(close_px.iloc[i].notna() & close_px.iloc[i].gt(0), prior)
    previous = pd.Series(0, index=codes)
    exits = pd.Series(False, index=codes)
    lots = {code: [] for code in codes}
    pieces = []
    for i, date in enumerate(dates):
        day = str(date.date())
        signal = i - config.lag
        scheduled = signal >= 0 and targets.iloc[signal].notna().all()
        if scheduled:
            exits = targets.iloc[signal].eq(0)
        fills = trades[trades.date == day]
        sold = fills[fills.shares < 0].groupby("code").shares.sum()
        assert all(-quantity <= previous[code] for code, quantity in sold.items()), "T+1"
        for fill in fills.itertuples():
            assert i > 0 and fill.price == open_px.loc[date, fill.code] and fill.price > 0
            buy = fill.shares > 0
            assert scheduled if buy else scheduled or exits[fill.code]
            assert abs(fill.shares) <= np.floor(np.nan_to_num(volume_shares.loc[dates[i - 1], fill.code], nan=0.0) * config.participation)
            reference = marks.loc[dates[i - 1], fill.code] - sum(
                event.per_share for event in events if event.code == fill.code and event.ex_date == day)
            rate = limit_rates.loc[date, fill.code]
            assert reference > 0 and not np.isnan(rate)
            if np.isfinite(rate):
                upper = np.floor(reference * (1 + rate) * 100 + .5 + 1e-10) / 100
                lower = np.floor(reference * (1 - rate) * 100 + .5 + 1e-10) / 100
                assert fill.price < upper - 1e-7 if buy else fill.price > lower + 1e-7
            quantity = abs(int(fill.shares))
            assert quantity <= (100_000 if is_star(fill.code) else 1_000_000)
            if is_star(fill.code):
                assert quantity >= 200 or (not buy and previous[fill.code] < 200 and quantity == previous[fill.code])
            elif buy or quantity < previous[fill.code]:
                assert quantity % 100 == 0
            notional = quantity * fill.price
            expected = dict(commission=config.commission,
                            stamp_duty=0.0 if buy else notional * config.stamp_duty,
                            transfer_fee=notional * config.transfer_fee,
                            slippage=notional * config.slippage)
            assert all(abs(getattr(fill, key) - value) < 1e-8 for key, value in expected.items())
            assert abs(fill.fee - sum(expected.values())) < 1e-8
            assert abs(fill.cash_change + fill.shares * fill.price + fill.fee) < 1e-8
            changes.loc[date, fill.code] += fill.shares
            flows.loc[date] += fill.cash_change
            if buy:
                lots[fill.code].append(dict(acquired=date, remaining=quantity))
            else:
                remaining = quantity
                for lot in lots[fill.code]:
                    allocated = min(remaining, lot["remaining"])
                    if allocated:
                        pieces.append(dict(code=fill.code, acquired=lot["acquired"], sold=date, quantity=allocated))
                    lot["remaining"] -= allocated
                    remaining -= allocated
                    if not remaining:
                        break
                assert remaining == 0
        previous += changes.loc[date]
        assert (previous >= 0).all()
    for code, items in lots.items():
        pieces.extend(dict(code=code, acquired=lot["acquired"], sold=None, quantity=lot["remaining"])
                      for lot in items if lot["remaining"])
    positions = changes.cumsum()
    np.testing.assert_array_equal(positions, result["positions"])
    dividends = pd.Series(0.0, index=dates)
    tax_paid, receivable, liability = dividends.copy(), dividends.copy(), dividends.copy()

    def tax_rate(acquired, day):
        return .2 if day <= acquired + pd.DateOffset(months=1) else .1 if day <= acquired + pd.DateOffset(years=1) else 0.0

    for event in events:
        record, ex, pay = map(pd.Timestamp, (event.record_date, event.ex_date, event.payment_date))
        entitled = [piece for piece in pieces if piece["code"] == event.code
                    and piece["acquired"] <= record and (piece["sold"] is None or piece["sold"] > record)]
        gross = sum(piece["quantity"] for piece in entitled) * event.per_share
        receivable.loc[(dates >= ex) & (dates < pay)] += gross
        if pay in dates:
            dividends.loc[pay] += gross
        for piece in entitled:
            value = piece["quantity"] * event.per_share
            sold = piece["sold"]
            settlement = max(sold, pay) if sold is not None else None
            if settlement is not None and settlement <= dates[-1]:
                tax_paid.loc[dates[dates.searchsorted(settlement)]] += value * tax_rate(piece["acquired"], sold)
            for day in dates[dates >= ex]:
                if settlement is not None and day >= settlement:
                    continue
                tax_day = day if sold is None or day < sold else sold
                liability.loc[day] += value * tax_rate(piece["acquired"], tax_day)
    cash = config.initial_cash + flows.cumsum() + dividends.cumsum() - tax_paid.cumsum()
    gross_nav = cash + receivable + (positions * marks).sum(axis=1)
    expected_daily = dict(cash=cash, receivable=receivable, dividend_cash=dividends, tax_paid=tax_paid,
                          tax_liability=liability, gross_nav=gross_nav, nav=gross_nav - liability)
    errors = {}
    for field, values in expected_daily.items():
        error = float(np.max(np.abs(values.to_numpy() - result["daily"][field].to_numpy())))
        assert error < 1e-6, (field, error)
        errors[field] = error
    return dict(days=len(dates), trades=len(trades), lot_pieces=len(pieces), maximum_errors=errors)
