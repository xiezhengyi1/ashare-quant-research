"""One stock, one net order per session, and two possible entry clocks."""
import pandas as pd


def minutes(raw):
    clocks = raw.time.astype(str).str.slice(8, 12)
    first = raw.loc[clocks.between("0935","1000")].groupby("date")
    assert first.size().eq(6).all() and first.volume.sum().gt(0).all()
    panel = (first.amount.sum()/first.volume.sum()).to_frame("vwap30")
    for stamp, fields in [("1000", {"close":"confirm"}), ("1010", {"open":"fill","volume":"volume"}),
                          ("1030", {"close":"confirm2"}), ("1040", {"open":"fill2","volume":"volume2"})]:
        row = raw.loc[clocks.eq(stamp)].set_index("date")
        assert row.index.is_unique and len(row) == len(panel)
        panel = panel.join(row[list(fields)].rename(columns=fields), validate="one_to_one")
    panel.index = pd.to_datetime(panel.index)
    assert panel.notna().all().all()
    return panel.sort_index()


def simulate(code, frame, rule, alert=False, slip=.0005, initial=100000):
    assert rule in ("early","late","conditional")
    cash, shares, pending_tax = float(initial), 0, 0.
    index, support, buy_day = 1., None, None
    rows = []
    for day, b in frame.iterrows():
        yesterday = index
        index *= b.close/b.prev_close
        dividend = shares*b.cash_dividend_per_share
        cash += dividend
        pending_tax += dividend
        credit = round(shares*(b.share_multiplier-1))
        shares += credit
        qty, cost, tax = 0, 0., 0.
        price, volume, clock = b.fill, b.volume, "10:05"
        reason = ""
        candidate = (b.tradable and b.ma5 > b.ma20 and b.open < b.prev_close and
                     b.confirm > b.open and (not alert or b.perp_return < 0))
        delayed = rule == "late" or (rule == "conditional" and b.confirm < b.vwap30)
        if shares:
            trend_exit = b.ma5 <= b.ma20
            support_exit = yesterday < support - 1e-12
            if b.tradable and volume > 0 and price > b.limit_down and (trend_exit or support_exit):
                assert buy_day < day
                qty = -shares
                reason = "trend" if trend_exit else "support"
                rate = .2 if day <= buy_day + pd.DateOffset(months=1) else .1 if day <= buy_day + pd.DateOffset(years=1) else 0.
                tax, pending_tax = rate*pending_tax, 0.
        elif candidate:
            if delayed:
                price, volume, clock = b.fill2, b.volume2, "10:35"
            if ((not delayed or b.confirm2 >= b.confirm) and volume > 0 and
                    price < min(b.prev_close,b.limit_up)):
                lots = int((cash-5)/(100*b.prev_close*(1+slip+.00001)))
                if lots >= (2 if code == "688825" else 1):
                    qty = lots*100
                    reason = "late_recovery" if delayed else "early_recovery"
                    buy_day = day
                    support = yesterday*b.low/b.prev_close  # First consulted on a later session.
        if qty:
            cost = 5 + abs(qty)*price*(slip+.00001+(.0005 if qty<0 else 0))
            cash -= qty*price + cost + tax
            shares += qty
        assert cash >= 0 and shares >= 0
        rows.append(dict(date=day, code=code, order=qty, fill=price, clock=clock if qty else "",
                         reason=reason, candidate=bool(candidate), delayed=bool(delayed),
                         opening=b.open, prior_ref=b.prev_close, confirm=b.confirm, vwap30=b.vwap30,
                         confirm2=b.confirm2, early_price=b.fill, late_price=b.fill2,
                         share_credit=credit, dividend=dividend, costs=cost, tax=tax,
                         shares=shares, cash=cash, close=b.close, nav=cash+shares*b.close))
    return pd.DataFrame(rows)
