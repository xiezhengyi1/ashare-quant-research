"""Close-confirmed support ratchet with next-session 10:05 execution."""
from collections import deque

import pandas as pd


def simulate(code, frame, window=0, alert=False, slip=.0005, initial=100000):
    lows = deque(maxlen=window)
    cash, shares, pending = float(initial), 0, 0.
    price_index = 1.
    support = entry_low = entry_price = None
    signal = ""
    buy_day = None
    journal = []
    for day, b in frame.iterrows():
        scale = price_index / b.prev_close
        price_index = scale * b.close
        dividend = shares*b.cash_dividend_per_share
        credit = round(shares*(b.share_multiplier-1))
        cash += dividend
        pending += dividend
        shares += credit
        qty, costs, tax, reason = 0, 0., 0., ""
        trend_weak = b.ma5 <= b.ma20
        if shares:
            if (trend_weak or signal) and b.tradable and b.volume > 0 and b.fill > b.limit_down:
                assert day > buy_day
                qty = -shares
                reason = "trend" if trend_weak else signal
                rate = .2 if day <= buy_day + pd.DateOffset(months=1) else .1 if day <= buy_day + pd.DateOffset(years=1) else 0.
                tax, pending = rate*pending, 0.
        elif (b.tradable and b.ma5 > b.ma20 and b.open < b.prev_close and b.confirm > b.open
              and (not alert or b.perp_return < 0) and b.volume > 0 and b.fill < min(b.prev_close,b.limit_up)):
            lots = int((cash-5)/(100*b.prev_close*(1+slip+.00001)))
            if lots >= (2 if code == "688825" else 1):
                qty, reason, buy_day = lots*100, "entry", day
                entry_price = scale*b.fill
        if qty:
            costs = 5 + abs(qty)*b.fill*(slip+.00001+(.0005 if qty<0 else 0))
            shares += qty
            cash -= qty*b.fill + costs + tax
        tested = support if shares and qty <= 0 else None
        signal = ""
        if shares:
            if qty > 0:
                lows.clear()
                entry_low = support = scale*b.low
            elif price_index < support - 1e-12:
                signal = "entry_low" if price_index < entry_low - 1e-12 else "trailing"
            if window:
                lows.append(scale*b.low)
                if len(lows) == window and price_index > entry_price:
                    support = max(support, min(lows))
        else:
            support = None
        assert cash >= 0 and shares >= 0
        journal.append(dict(date=day, code=code, order=qty, fill=b.fill, reason=reason,
                            close_test_level=tested, next_level=support, close_index=price_index,
                            close_signal=signal, opening=b.open, prior_ref=b.prev_close,
                            share_credit=credit, dividend=dividend, costs=costs, tax=tax,
                            shares=shares,cash=cash,close=b.close,nav=cash+shares*b.close))
    return pd.DataFrame(journal)
