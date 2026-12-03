"""Compare the two registered exits on the isolated 2024–2025 SZ300308 sample."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent / "data_audit/train_csi800_2023_2025"
START_CASH = 100_000
ACTIONS = {
    "2024-06-06": (.45, 1.4, .4408015, 1.3918236),
    "2025-06-19": (.50, 1., .50, 1.),
    "2025-10-13": (.40, 1., .40, 1.),
}


def daily_data():
    dates = pd.read_csv(SOURCE / "calendars/day.txt", header=None, names=["date"], parse_dates=["date"])
    assert dates.date.max() == pd.Timestamp("2025-12-31")
    data = dates.set_index("date")
    for field in ("open", "high", "low", "close", "factor", "volume"):
        values = np.fromfile(SOURCE / f"features/sz300308/{field}.day.bin", dtype="<f4")
        assert values[0] == 0 and len(values) == len(data) + 1
        data[field] = values[1:].astype(float)
    for field in ("open", "high", "low", "close"):
        data[field] = (data[field] / data.factor).round(2)
    data = data.loc["2023-11-01":].copy()
    data["volume"] = (data.volume * data.factor * 100).round()
    data["dividend"] = 0.
    data["multiplier"] = 1.
    data["prev_close"] = data.close.shift()
    for date, (dividend, multiplier, ref_cash, ref_multiplier) in ACTIONS.items():
        data.loc[date, "dividend"] = dividend
        data.loc[date, "multiplier"] = multiplier
        data.loc[date, "prev_close"] = round((data.loc[date, "prev_close"] - ref_cash) / ref_multiplier, 2)
    index = (data.close / data.prev_close).cumprod()
    data["adjusted_low"] = index * data.low / data.close
    data["adjusted_close"] = index
    data["prior_adjusted_close"] = index.shift()
    data["ma5"] = index.rolling(5).mean().shift()
    data["ma20"] = index.rolling(20).mean().shift()
    data["limit_up"] = np.floor(data.prev_close * 120 + .5000001) / 100
    data["limit_down"] = np.floor(data.prev_close * 80 + .5000001) / 100
    data["low_open"] = data.open < data.prev_close
    data["uptrend"] = data.ma5 > data.ma20
    data["proxy_entry_signal"] = data.low_open & data.uptrend & (data.close > data.open) & (data.close < data.prev_close)
    data["prior_proxy_entry"] = data.proxy_entry_signal.shift(fill_value=False)
    data["prior_adjusted_low"] = data.adjusted_low.shift()
    data["prior_date"] = data.index.to_series().shift()
    return data.loc["2024":]


def simulate(data, model, use_minute):
    cash, shares, signal_low = START_CASH, 0, np.nan
    tax_base, buy_day = 0., None
    rows = []
    for row in data.itertuples():
        day = row.Index
        dividend = shares * row.dividend
        cash += dividend
        tax_base += dividend
        shares = round(shares * row.multiplier)
        price = row.fill if use_minute else row.open
        if use_minute:
            entry = row.low_open and row.uptrend and row.confirm > row.open and price < row.prev_close
            entry_low, signal_date, budget_cap = row.adjusted_low, day, row.prev_close
        else:
            entry = row.prior_proxy_entry
            entry_low, signal_date, budget_cap = row.prior_adjusted_low, row.prior_date, row.limit_up
        if model == "buy_hold":
            entry = day == data.index[0]
            entry_low, signal_date, budget_cap = np.nan, day, row.limit_up
        invalidated = shares > 0 and row.prior_adjusted_close < signal_low - 1e-10
        ma_exit = model != "buy_hold" and shares > 0 and row.ma5 <= row.ma20
        reason, order, tax = "", 0, 0.
        if not shares and entry and price < row.limit_up and row.volume > 0:
            order = int((cash - 5) / (100 * budget_cap * 1.00051)) * 100
            if order:
                buy_day, signal_low, reason = day, entry_low, "entry"
        elif price > row.limit_down and row.volume > 0 and (ma_exit or (model == "invalidation" and invalidated)):
            order = -shares
            reason = "ma" if ma_exit else "invalidation"
            rate = .2 if day <= buy_day + pd.DateOffset(months=1) else .1 if day <= buy_day + pd.DateOffset(years=1) else 0.
            tax, tax_base = tax_base * rate, 0.
        fee = 5 + abs(order) * price * (.00051 + (.0005 if order < 0 else 0)) if order else 0.
        cash -= order * price + fee + tax
        shares += order
        assert cash >= 0 and shares >= 0
        rows.append(dict(date=day, year=day.year, model=model, entry_candidate=entry,
                         entry_signal_date=signal_date if order > 0 else pd.NaT, signal_low_adjusted=signal_low,
                         ma_exit=ma_exit, invalidated=invalidated, reason=reason, order=order, price=price,
                         fee=fee, tax=tax, dividend=dividend, cash=cash, shares=shares, nav=cash + shares * row.close,
                         participation=abs(order) / row.minute_volume if use_minute else np.nan))
    return pd.DataFrame(rows)


def summary(ledger):
    rows = []
    for (model, year), book in ledger.groupby(["model", "year"]):
        nav = book.nav
        rows.append(dict(model=model, year=int(year), dates=len(book), entry_candidates=int(book.entry_candidate.sum()),
                         buys=int((book.order > 0).sum()), sells=int((book.order < 0).sum()),
                         invalidation_sells=int((book.reason == "invalidation").sum()), final=nav.iloc[-1],
                         ret=nav.iloc[-1] / START_CASH - 1,
                         drawdown=(nav / nav.cummax().clip(lower=START_CASH) - 1).min(),
                         final_shares=int(book.shares.iloc[-1]), fees=book.fee.sum(), tax=book.tax.sum(),
                         dividends=book.dividend.sum(), max_participation=book.participation.max()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--minute", type=Path)
    modes.add_argument("--daily-proxy", action="store_true")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    daily = daily_data()
    daily.to_csv(ROOT / "daily_300308.csv")
    if args.minute:
        minutes = pd.read_csv(args.minute, parse_dates=["date"], usecols=["date", "confirm", "fill", "volume"])
        minutes = minutes.set_index("date").sort_index().rename(columns={"volume": "minute_volume"})
        assert minutes.index.equals(daily.index[daily.volume > 0])
        daily = daily.join(minutes, validate="one_to_one")
        active = daily.volume > 0
        for field in ("confirm", "fill"):
            assert daily.loc[active, field].between(daily.loc[active, "low"], daily.loc[active, "high"]).all()
        assert (daily.loc[active, "minute_volume"] > 0).all()
    ledger = pd.concat([simulate(year, model, bool(args.minute))
                        for model in ("ma", "invalidation") for _, year in daily.groupby(daily.index.year)])
    scores = summary(ledger)
    ranking = scores.groupby("model")[["ret", "drawdown"]].min()
    selected = max(ranking.index, key=lambda model: (*ranking.loc[model], model == "ma"))
    mode = "minute" if args.minute else "daily_proxy"
    reference = pd.concat([simulate(year, "buy_hold", bool(args.minute))
                           for _, year in daily.groupby(daily.index.year)])
    benchmark = summary(reference)
    reference.to_csv(ROOT / f"{mode}_benchmark_ledger.csv", index=False)
    benchmark.to_csv(ROOT / f"{mode}_benchmark_scores.csv", index=False)
    ledger.to_csv(ROOT / f"{mode}_ledger.csv", index=False)
    scores.to_csv(ROOT / f"{mode}_scores.csv", index=False)
    inputs = [ROOT / "daily_300308.csv", ROOT / "PROTOCOL.md", Path(__file__)]
    if args.minute:
        inputs.append(args.minute)
    lock = dict(symbol="300308", sample=[2024, 2025], execution=mode, selected_exit=selected,
                ranking=ranking.to_dict("index"),
                sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs})
    if args.lock:
        (ROOT / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(pd.concat([scores, benchmark]).round(6).to_string(index=False))
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()

