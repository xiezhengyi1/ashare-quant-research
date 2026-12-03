"""Fixed, rolling-low and volatility-based close-confirmed exits."""
from collections import deque

import numpy as np
import pandas as pd


def add_atr(frame):
    """Add the 20-session mean true range as a fraction of adjusted close."""
    close_index = (frame.close / frame.prev_close).cumprod()
    prior_index = close_index.shift(fill_value=1.)
    raw_range = np.maximum(frame.high, frame.prev_close) - np.minimum(frame.low, frame.prev_close)
    true_range = raw_range * (prior_index / frame.prev_close)
    return frame.assign(atr_fraction=true_range.rolling(20).mean() / close_index)


def simulate(code, frame, rule, alert=False, slip=.0005, initial=100000):
    window, atr_multiple = {"fixed": (0, 0), "low3": (3, 0), "atr2": (0, 2), "atr3": (0, 3)}[rule]
    lows = deque(maxlen=window)
    cash, shares, pending = float(initial), 0, 0.
    price_index = 1.
    support = entry_low = entry_price = highest_close = None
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
                highest_close = price_index
            elif price_index < support - 1e-12:
                signal = "entry_low" if price_index < entry_low - 1e-12 else "trailing"
            if window:
                lows.append(scale*b.low)
                if len(lows) == window and price_index > entry_price:
                    support = max(support, min(lows))
            if atr_multiple:
                highest_close = max(highest_close, price_index)
                if price_index > entry_price and pd.notna(b.atr_fraction):
                    atr = b.atr_fraction * price_index
                    support = max(support, highest_close - atr_multiple * atr)
        else:
            support = None
        assert cash >= 0 and shares >= 0
        journal.append(dict(date=day, code=code, order=qty, fill=b.fill, reason=reason,
                            close_test_level=tested, next_level=support, close_index=price_index,
                            close_signal=signal, opening=b.open, prior_ref=b.prev_close,
                            share_credit=credit, dividend=dividend, costs=costs, tax=tax,
                            shares=shares,cash=cash,close=b.close,nav=cash+shares*b.close))
    return pd.DataFrame(journal)
