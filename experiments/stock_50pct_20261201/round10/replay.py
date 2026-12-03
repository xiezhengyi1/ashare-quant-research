"""Replay pre-auction signals against raw A-share bars, in Beijing time."""
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PAIRS = {"300308": "ZHONGJIUSDT", "688825": "CXMTUSDT"}


def session_panel(code, symbol):
    spot = pd.read_csv(ROOT / "spot" / f"{code}.csv", parse_dates=["date"]).set_index("date").sort_index()
    bars = pd.read_csv(ROOT / "perp" / f"{symbol}.csv")
    index = pd.to_datetime(bars.open_time, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    traded = bars.set_index(index).query("volume > 0").close
    prev = spot.index.to_series().shift()
    spot["perp_at_prev_close"] = (prev + pd.Timedelta(hours=14, minutes=45)).map(traded)
    spot["perp_before_auction"] = (spot.index.to_series() + pd.Timedelta(hours=9)).map(traded)
    spot["overnight"] = spot.perp_before_auction / spot.perp_at_prev_close - 1
    spot["gap"] = spot.open / spot.prev_close - 1
    return spot.loc[:"2026-11-30"]


def evaluate(frame):
    sample = frame.loc[frame.tradable.eq(1), ["overnight", "gap"]].dropna()
    directional = sample.loc[sample.overnight.ne(0) & sample.gap.ne(0)]
    up = directional.overnight.gt(0)
    high = directional.gap.gt(0)
    return dict(first=str(sample.index[0].date()), last=str(sample.index[-1].date()),
                n=len(sample), directions=len(up), hits=int((up == high).sum()),
                majority_count=int(max(high.sum(), (~high).sum())),
                up_high=int((up & high).sum()), down_low=int((~up & ~high).sum()),
                up_low=int((up & ~high).sum()), down_high=int((~up & high).sum()),
                zero_gap=int(sample.gap.eq(0).sum()), zero_signal=int(sample.overnight.eq(0).sum()),
                rank_corr=float(sample.overnight.rank().corr(sample.gap.rank())))


def ledger(code, frame, style):
    quantity = 0
    cash = 100_000.
    income = 0.
    stampable_dividends = 0.
    bought = None
    daily, trades = [], []
    for day, bar in frame.iterrows():
        assert bar.share_multiplier == 1
        if quantity and bar.cash_dividend_per_share:
            dividend = quantity * bar.cash_dividend_per_share
            cash += dividend
            income += dividend
            stampable_dividends += dividend
        signal = bar.overnight if style == "signal" else 1
        order_qty = 0
        if bar.tradable and signal > 0 and not quantity and bar.open < bar.limit_up:
            lots = int((cash - 5) / (bar.limit_up * 100 * 1.00051))
            if lots >= (2 if code == "688825" else 1):
                order_qty = 100 * lots
                bought = day
        elif bar.tradable and signal < 0 and quantity and bar.open > bar.limit_down:
            assert bought < day
            order_qty = -quantity
        if order_qty:
            notional = abs(order_qty) * bar.open
            expenses = 5 + notional * (.00051 + (.0005 if order_qty < 0 else 0))
            tax = 0.
            if order_qty < 0:
                # Dividend holding period runs from acquisition to the day before sale.
                tax_rate = .2 if day <= bought + pd.DateOffset(months=1) else .1
                tax = stampable_dividends * tax_rate
                stampable_dividends = 0.
            cash -= order_qty * bar.open + expenses + tax
            quantity += order_qty
            trades.append((day, code, style, order_qty, bar.open, expenses, tax))
        assert cash >= 0 and quantity >= 0
        daily.append((day, code, style, cash, quantity, bar.close, income, cash + quantity * bar.close))
    return daily, trades


def main():
    panels = {code: session_panel(code, symbol) for code, symbol in PAIRS.items()}
    dates = pd.concat([v.overnight for v in panels.values()], axis=1).dropna().index
    first = dates.min()
    prediction = {code: evaluate(frame) for code, frame in panels.items()}
    rows, fills = [], []
    for code, frame in panels.items():
        frame.loc[frame.overnight.notna()].rename_axis("date").to_csv(ROOT / f"pairs_{code}.csv")
        for style in ("signal", "hold"):
            daily, trades = ledger(code, frame.loc[first:], style)
            rows.extend(daily)
            fills.extend(trades)
    daily = pd.DataFrame(rows, columns="date code style cash shares close cumulative_dividends nav".split())
    trades = pd.DataFrame(fills, columns="date code style shares price costs dividend_tax".split())
    daily.to_csv(ROOT / "daily.csv", index=False)
    trades.to_csv(ROOT / "trades.csv", index=False)
    books = {}
    for style, group in daily.groupby("style"):
        assert group.groupby("date").size().eq(2).all()
        nav = group.groupby("date").nav.sum()
        last = group.loc[group.date == nav.index[-1]]
        fills = trades.query("style == @style")
        for row in last.itertuples():
            own = fills.query("code == @row.code")
            expected_cash = 100000 + row.cumulative_dividends - (own.shares * own.price + own.costs + own.dividend_tax).sum()
            assert abs(expected_cash - row.cash) < 1e-7 and own.shares.sum() == row.shares
        books[style] = dict(sessions=len(nav), first=str(first.date()), last=str(nav.index[-1].date()),
                            end=float(nav.iloc[-1]), max_drawdown=float((nav / nav.cummax().clip(lower=200000) - 1).min()),
                            orders=len(fills), costs=float(fills.costs.sum()), dividend_tax=float(fills.dividend_tax.sum()),
                            positions={r.code: int(r.shares) for r in last.itertuples()})
    results = dict(prediction=prediction, books=books)
    (ROOT / "result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
