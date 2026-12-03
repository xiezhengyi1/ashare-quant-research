"""Replay the previously trained strategy on ten fixed, independently funded stocks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round15.train.train import metrics
from ..round17.engine import add_atr, simulate
from .freeze import BASE, HERE, digest


def verify_files(hashes):
    for path, expected in hashes.items():
        assert digest(BASE / path) == expected, path


def calendar(year):
    if year == 2026:
        path = BASE / "round17/accounts.csv"
        days = pd.read_csv(path, usecols=["date"]).date.drop_duplicates().sort_values()
    else:
        path = BASE / "data_audit/train_csi800_2023_2025/calendars/day.txt"
        days = pd.read_csv(path, names=["date"]).date
    return pd.DatetimeIndex(pd.to_datetime(days[days.str.startswith(str(year))]), name="date")


def main(stage):
    verify_files(json.loads((HERE / "rule_lock.json").read_bytes()))
    if stage == "test":
        verify_files(json.loads((HERE / "train/inputs.json").read_bytes()))
    design = json.loads((HERE / "design.json").read_bytes())
    stocks = design["stocks"]
    initial = design["initial_cash"] / len(stocks)
    years = design["fit"] if stage == "train" else [2026]
    calendars = {year: calendar(year) for year in years}
    rules = [(design["primary"], design["primary"], design["slippage"]),
             (design["control"], design["control"], design["slippage"]),
             ("stress", design["primary"], design["stress_slippage"])]
    files, books = [], []
    for code in stocks:
        path = HERE / "data" / stage / f"{code}.csv"
        files.append(path)
        panel = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        assert panel.index.is_unique and panel.index.is_monotonic_increasing
        assert panel.index[-1] == calendars[years[-1]][-1]
        assert panel.close.gt(0).all() and panel.prev_close.gt(0).all()
        price = panel.close.div(panel.prev_close).cumprod()
        for window in (5, 20):
            panel[f"ma{window}"] = price.rolling(window).mean().shift()
        panel = add_atr(panel)
        for year in years:
            trade = panel.loc[str(year)]
            assert trade.index.equals(calendars[year]), (code, year)
            assert trade[["ma5", "ma20", "atr_fraction"]].notna().all().all()
            active = trade[trade.tradable.eq(1)]
            assert active[["open","high","low","close","prev_close","confirm","fill","volume",
                           "limit_up","limit_down"]].notna().all().all()
            assert (active.low.le(active.fill) & active.fill.le(active.high)).all()
            for label, rule, slip in rules:
                book = simulate(code, trade, rule, slip=slip, initial=initial)
                book["tradable"] = trade.tradable.to_numpy()
                books.append(book.assign(year=year, model=f"{year}_{label}", rule=label))
    ledger = pd.concat(books, ignore_index=True)
    summary = pd.DataFrame([dict(year=year, rule=rule, **metrics(group, design["initial_cash"]))
                            for (year, rule), group in ledger.groupby(["year", "rule"])])
    output = HERE / stage
    output.mkdir(exist_ok=True)
    ledger.to_csv(output / "accounts.csv", index=False)
    summary.to_csv(output / "portfolio.csv", index=False)
    paths = [*files, HERE / "rule_lock.json"]
    if stage == "train":
        paths.append(output / "portfolio.csv")
    hashes = {p.relative_to(BASE).as_posix(): digest(p) for p in paths}
    (output / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(summary[["year", "rule", "final", "net_return", "max_drawdown", "buys", "sells", "costs"]].to_string(index=False))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["train", "test"])
    main(arg.parse_args().stage)
