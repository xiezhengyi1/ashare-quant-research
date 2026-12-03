"""Close-auction replay and cash P&L attribution for the two-stock account."""
import argparse
from decimal import Decimal as D
from pathlib import Path

import pandas as pd

from ..round10.replay import PAIRS


ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "round10"
FIRST = "2026-08-19"
MODELS = ("direction", "perp_close", "spot_close", "hold")


def load(code, fresh):
    frame = pd.read_csv(PREV / f"pairs_{code}.csv", parse_dates=["date"]).set_index("date")
    if fresh:
        day = pd.Timestamp("2026-12-01")
        spot = pd.read_csv(ROOT / "fresh/spot.csv", dtype={"code": str}).set_index("code").loc[code]
        recent = pd.read_csv(ROOT / "fresh/perp.csv").set_index("symbol").loc[PAIRS[code]]
        bars = pd.read_csv(PREV / "perp" / f"{PAIRS[code]}.csv").set_index("open_time")
        prev_ms = pd.Timestamp("2026-11-30 14:45+08:00").value // 1_000_000
        assert recent.open_time == pd.Timestamp("2026-12-01 09:00+08:00").value // 1_000_000
        assert bars.at[prev_ms, "volume"] > 0 and recent.volume > 0 and pd.Timestamp(spot.date) == day
        spot["perp_at_prev_close"] = bars.at[prev_ms, "close"]
        spot["perp_before_auction"] = recent.close
        frame = pd.concat([frame, pd.DataFrame([spot], index=[day])])
    frame["yesterday"] = frame.close.shift()
    frame = frame.loc[FIRST:].copy()
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert frame.tradable.eq(1).all() and frame.share_multiplier.eq(1).all()
    return frame


def target(bar, model):
    if model == "hold":
        return 1
    a, b = (D(str(x)) for x in (bar.perp_before_auction, bar.perp_at_prev_close))
    if model == "direction":
        return a - b
    ref, opening = (D(str(x)) for x in (bar.prev_close, bar.open))
    if model == "spot_close":
        return ref - opening
    return ref * a - opening * b


def replay(frame, code, model):
    at_open = model in ("direction", "hold")
    cash, shares, deferred, last_nav = 100000., 0, 0., 100000.
    buy_day = None
    journal = []
    for day, bar in frame.iterrows():
        held = shares
        dividend = held * bar.cash_dividend_per_share
        cash += dividend
        deferred += dividend
        signal = target(bar, model)
        fill = bar.open if at_open else bar.close
        qty = 0
        if signal > 0 and not held and fill < bar.limit_up:
            lots = int((cash - 5) / (bar.limit_up * 100 * 1.00051))
            if lots >= (2 if code == "688825" else 1):
                qty = lots * 100
                buy_day = day
        elif signal < 0 and held and fill > bar.limit_down:
            assert buy_day < day
            qty = -held
        cost, tax = 0., 0.
        if qty:
            cost = 5 + abs(qty) * fill * (.00051 + (.0005 if qty < 0 else 0))
            if qty < 0:
                tax = deferred * (.2 if day <= buy_day + pd.DateOffset(months=1) else .1)
                deferred = 0.
            cash -= qty * fill + cost + tax
            shares += qty
        gap = held * (bar.open - bar.yesterday) if held else 0.
        session = (shares if at_open else held) * (bar.close - bar.open)
        nav = cash + shares * bar.close
        assert cash >= 0 and abs(nav-last_nav-gap-session-dividend+cost+tax) < 1e-7
        journal.append(dict(date=day, code=code, model=model, prev_shares=held, order=qty,
                            fill_price=fill if qty else None, shares=shares, cash=cash, gap=gap,
                            session=session, dividend=dividend, costs=cost, tax=tax, nav=nav))
        last_nav = nav
    return journal


def summarize(rows):
    out = []
    for model, pack in rows.groupby("model"):
        daily = pack.groupby("date").sum(numeric_only=True)
        assert pack.groupby("date").size().eq(2).all()
        nav = daily.nav
        out.append(dict(model=model, end=nav.iloc[-1], ret=nav.iloc[-1]/200000-1,
                        maxdd=(nav/nav.cummax().clip(lower=200000)-1).min(),
                        orders=pack.order.ne(0).sum(), **daily[["gap","session","dividend","costs","tax"]].sum()))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    fresh = parser.parse_args().fresh
    books = []
    for code in PAIRS:
        panel = load(code, fresh)
        for model in MODELS:
            books.extend(replay(panel, code, model))
    rows = pd.DataFrame(books)
    old = pd.read_csv(PREV / "daily.csv", dtype={"code":str}, parse_dates=["date"])
    old["model"] = old["style"].replace({"signal":"direction"})
    matched = old.merge(rows, on=["date","code","model"], validate="one_to_one")
    assert len(matched) == len(old) and (matched.nav_x - matched.nav_y).abs().max() < 1e-7
    historical = rows.loc[rows.date <= "2026-11-30"]
    results = summarize(historical)
    results.to_csv(ROOT / "summary.csv", index=False)
    rows.to_csv(ROOT / "accounts.csv", index=False)
    print(results.round(4).to_string(index=False))
    if fresh:
        extra = rows[rows.date == "2026-12-01"].groupby("model")
        day = extra[["gap","session","dividend","costs","tax","nav"]].sum()
        day["pnl"] = day.nav - results.set_index("model").end
        day["ret_day"] = day.pnl / results.set_index("model").end
        day["orders"] = extra.order.agg(lambda qty: qty.ne(0).sum())
        day.to_csv(ROOT / "fresh/continuation.csv")
        print(day.round(4).to_string())


if __name__ == "__main__":
    main()
