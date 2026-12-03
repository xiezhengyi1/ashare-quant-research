"""Replay the sealed 2026 exit rules on continuous, separately funded accounts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round15.train.train import metrics
from ..round15.validate import panel
from .engine import add_atr, simulate


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
PRESAMPLE = PROJECT / "round16/presample"
FIRST = "2026-01-05"
SPLICE = "2026-08-19"
END = "2026-12-02"
INITIAL = 100_000
DAILY = ["open", "high", "low", "close", "prev_close", "limit_up", "limit_down",
         "tradable", "cash_dividend_per_share", "share_multiplier"]
MINUTE = ["confirm", "fill", "volume", "perp_return"]


def read_daily(path):
    return pd.read_csv(path, index_col="date", parse_dates=["date"]).sort_index()


def match_daily(left, right):
    dates = left.index.intersection(right.index)
    assert len(dates)
    np.testing.assert_allclose(left.loc[dates, DAILY], right.loc[dates, DAILY], rtol=0, atol=1e-8)


def load_frames():
    early = read_daily(PRESAMPLE / "daily.csv")[DAILY]
    early_minute = read_daily(PRESAMPLE / "minutes.csv")
    early_calendar = pd.read_csv(PRESAMPLE / "calendar_baostock.csv", parse_dates=["calendar_date"])
    early_dates = pd.DatetimeIndex(early_calendar.loc[early_calendar.is_trading_day.eq(1), "calendar_date"])
    assert early_dates.equals(early_minute.index) and early_dates.equals(early.loc[FIRST:].index)
    common = {code: panel(code, exchange) for code, exchange in (("300308", "sz"), ("688825", "sh"))}
    common_dates = common["300308"].index
    assert common_dates.equals(common["688825"].index)
    assert (str(common_dates[0].date()), str(common_dates[-1].date())) == (SPLICE, END)
    calendar = early_dates.append(common_dates)
    frames, marks = {}, {}
    for code, paired in common.items():
        spot = read_daily(PROJECT / "round10/spot" / f"{code}.csv")[DAILY]
        match_daily(spot, paired)
        if code == "300308":
            match_daily(early, spot)
            history = pd.concat([early, paired[DAILY]])
            minute = pd.concat([early_minute, paired[MINUTE]])
        else:
            history = pd.concat([spot.loc[spot.index < SPLICE], paired[DAILY]])
            minute = paired[MINUTE]
        assert history.index.is_unique and history.index.is_monotonic_increasing
        index = history.close.div(history.prev_close).cumprod()
        for days in (5, 20):
            history[f"ma{days}"] = index.rolling(days).mean().shift()
        if code == "688825":
            assert history.loc[history.index < SPLICE, "ma20"].isna().all()
        frame = add_atr(history).join(minute, how="inner", validate="one_to_one")
        assert frame.index.equals(minute.index)
        assert frame[["confirm", "fill"]].apply(lambda p: p.between(frame.low, frame.high)).all().all()
        assert frame.volume.gt(0).all() and frame.tradable.eq(1).all()
        assert frame.loc[SPLICE:"2026-12-01", "perp_return"].notna().all()
        assert frame.loc[END, "open"] >= frame.loc[END, "prev_close"]
        frames[code] = frame
        marks[code] = history.reindex(calendar)
    return frames, marks, calendar


def cash_days(code, marks):
    marks = marks.loc[marks.index < SPLICE]
    return pd.DataFrame(dict(date=marks.index, code=code, order=0, reason="", close_signal="",
                             opening=marks.open.to_numpy(), prior_ref=marks.prev_close.to_numpy(),
                             share_credit=0, dividend=0., costs=0., tax=0., shares=0, cash=INITIAL,
                             close=marks.close.to_numpy(), nav=INITIAL, minute_observed=False))


def replay(frames, marks, challenger, selected):
    books = []
    variants = [("fixed", "fixed", .0005), ("low3", "low3", .0005),
                ("challenger", challenger, .0005), ("selected", selected, .0005),
                ("stress", selected, .001)]
    for market in ("all", "overseas"):
        for role, rule, slip in variants:
            for code, frame in frames.items():
                book = simulate(code, frame, rule, alert=market == "overseas", slip=slip,
                                initial=INITIAL).assign(minute_observed=True)
                if code == "688825":
                    book = pd.concat([cash_days(code, marks[code]), book], ignore_index=True)
                indicators = frame[["ma5", "ma20", "atr_fraction", "perp_return"]]
                book = book.join(indicators, on="date", validate="one_to_one")
                books.append(book.assign(model=f"{market}_{role}", market=market, rule=rule, slip=slip))
    ledger = pd.concat(books, ignore_index=True)
    ledger["quote_1005"] = ledger.fill
    ledger["fill"] = ledger.fill.where(ledger.order.ne(0))
    for (_, code), own in ledger.groupby(["model", "code"], sort=False):
        traded = own.order.ne(0)
        buys = own.loc[own.order.gt(0)]
        sells = own.loc[own.order.lt(0)]
        assert buys.order.mod(100).eq(0).all()
        assert buys.order.ge(200 if code == "688825" else 100).all()
        assert buys.opening.lt(buys.prior_ref).all() and buys.fill.lt(buys.prior_ref).all()
        assert (-sells.order).le(own.shares.shift(fill_value=0).loc[sells.index] + sells.share_credit).all()
        amount = own.order * own.fill.where(traded, 0)
        shares = (own.order + own.share_credit).cumsum()
        cash = INITIAL + (own.dividend - own.costs - own.tax - amount).cumsum()
        valuation = own.shares * own.close.where(own.shares.ne(0), 0)
        np.testing.assert_array_equal(shares, own.shares)
        np.testing.assert_allclose(cash, own.cash, rtol=0, atol=1e-7)
        np.testing.assert_allclose(own.cash + valuation, own.nav, rtol=0, atol=1e-7)
        assert own.loc[traded, "minute_observed"].all()
    return ledger


def reconcile(ledger):
    early = pd.read_csv(PRESAMPLE / "accounts.csv", dtype={"code": str}, parse_dates=["date"])
    late = pd.read_csv(PROJECT / "round16/accounts.csv", dtype={"code": str}, parse_dates=["date"])
    # The continuous A-share account carries its actual August 18 state forward.
    # The strict overseas account starts the paired window with both original cash balances.
    sections = [(early, "original", "all_fixed", "presample"),
                (early, "selected", "all_low3", "presample"),
                (late, "overseas_prior", "overseas_fixed", "paired"),
                (late, "overseas_selected", "overseas_low3", "paired")]
    checks = []
    fields = ["order", "shares", "cash", "nav", "costs", "tax", "dividend", "share_credit"]
    for old, old_model, new_model, period in sections:
        old = old.loc[old.model.eq(old_model)]
        new = ledger.loc[ledger.model.eq(new_model)]
        rows = old.merge(new, on=["code", "date"], suffixes=("_r16", "_r17"), validate="one_to_one")
        assert len(rows) == len(old)
        for field in fields:
            delta = rows[f"{field}_r17"] - rows[f"{field}_r16"]
            np.testing.assert_allclose(delta, 0, rtol=0, atol=1e-7)
            rows[f"{field}_delta"] = delta
        trades = rows.order_r17.ne(0)
        np.testing.assert_allclose(rows.loc[trades, "fill_r17"], rows.loc[trades, "fill_r16"], rtol=0, atol=1e-8)
        checks.append(rows[["date", "code", "model_r16", "model_r17",
                            *[f"{field}_delta" for field in fields]]].assign(period=period))
    return pd.concat(checks, ignore_index=True)


def summarize(ledger, initial, groups):
    output = []
    for _, rows in ledger.groupby(groups, sort=False):
        stats = metrics(rows, initial)
        last = rows.loc[rows.date.eq(rows.date.max())]
        exposure = (last.shares * last.close).sum()
        output.append({**{key: rows[key].iloc[0] for key in groups},
                       "rule": rows.rule.iloc[0], "slip": rows.slip.iloc[0],
                       "first": rows.date.min().date(), "last": rows.date.max().date(),
                       "days": rows.date.nunique(), "pnl": stats["final"] - initial,
                       "trailing_sells": int(rows.reason.eq("trailing").sum()),
                       "final_cash": last.cash.sum(), "final_exposure": exposure, **stats})
    return pd.DataFrame(output)


def main():
    lock = json.loads((ROOT / "train/lock.json").read_bytes())
    for source, expected in lock["sha256"].items():
        assert hashlib.sha256((PROJECT / source).read_bytes()).hexdigest() == expected, source
    frames, marks, calendar = load_frames()
    ledger = replay(frames, marks, lock["challenger"], lock["selected"])
    for _, own in ledger.groupby(["model", "code"], sort=False):
        assert pd.DatetimeIndex(own.date).equals(calendar)
    overseas_early = ledger.loc[ledger.market.eq("overseas") & ledger.date.lt(SPLICE)]
    assert overseas_early.nav.eq(INITIAL).all() and overseas_early.shares.eq(0).all()
    overseas_buys = ledger.loc[ledger.market.eq("overseas") & ledger.order.gt(0)]
    assert overseas_buys.date.ge(SPLICE).all() and overseas_buys.perp_return.lt(0).all()
    comparison = reconcile(ledger)
    summary = summarize(ledger, 2 * INITIAL, ["model"])
    stocks = summarize(ledger, INITIAL, ["model", "code"])
    ledger.to_csv(ROOT / "accounts.csv", index=False)
    ledger.loc[ledger.order.ne(0)].to_csv(ROOT / "fills.csv", index=False)
    ledger.loc[ledger.date.between("2026-08-18", SPLICE)].to_csv(ROOT / "splice_ledger.csv", index=False)
    comparison.to_csv(ROOT / "reconciliation.csv", index=False)
    summary.to_csv(ROOT / "validation.csv", index=False)
    stocks.to_csv(ROOT / "stocks.csv", index=False)
    print(summary.drop(columns="final_shares").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
