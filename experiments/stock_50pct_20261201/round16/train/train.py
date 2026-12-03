"""Fit the exit window in 2024 and lock the rule after the 2025 gate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...round15.train import train as previous
from ..engine import simulate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
BASELINE = BASE / "round15/train/accounts.csv"
WINDOWS = (0, 3, 5)
SLIP = .0005


def compare_baseline(ledger):
    keys = ["year", "code", "date"]
    reference = previous.read(BASELINE, dtype={"code": str}).query("rule == 'early'")
    expected = reference.set_index(keys).sort_index()
    actual = ledger.query("window == 0").set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    counts = ["order", "shares", "share_credit"]
    np.testing.assert_array_equal(actual[counts], expected[counts])
    values = ["fill", "costs", "tax", "dividend", "cash", "close", "nav"]
    np.testing.assert_allclose(actual[values], expected[values], rtol=0, atol=1e-7)
    difference = actual.nav.sub(expected.nav).abs().groupby(level=["year", "code"])
    return [dict(year=int(year), code=code, days=len(rows), max_daily_nav_difference=float(rows.max()))
            for (year, code), rows in difference]


def main():
    frames, paths = previous.load()
    initial = previous.INITIAL
    total_initial = initial * len(frames)
    ledger = pd.concat(
        [simulate(code, frame.loc[str(year)], window=window, slip=SLIP, initial=initial)
         .assign(year=year, window=window)
         for year in previous.YEARS for window in WINDOWS for code, frame in frames.items()],
        ignore_index=True,
    )
    reconciliation = compare_baseline(ledger)
    annual = {}
    stock_rows, portfolio_rows = [], []
    for (year, window), rows in ledger.groupby(["year", "window"], sort=False):
        portfolio = previous.metrics(rows, total_initial)
        stocks = {code: previous.metrics(book, initial) for code, book in rows.groupby("code")}
        annual.setdefault(year, {})[window] = dict(portfolio=portfolio, stocks=stocks)
        portfolio_rows.append(dict(year=year, window=window, **portfolio))
        stock_rows.extend(dict(year=year, window=window, code=code, **values) for code, values in stocks.items())

    fit = annual[2024]
    challenger = max(WINDOWS[1:], key=lambda window: (
        fit[window]["portfolio"]["net_return"], fit[window]["portfolio"]["max_drawdown"], window
    ))
    base, tested = annual[2025][0], annual[2025][challenger]
    improved = [code for code in frames
                if tested["stocks"][code]["net_return"] > base["stocks"][code]["net_return"]]
    gates = dict(higher_net_return=tested["portfolio"]["net_return"] > base["portfolio"]["net_return"],
                 drawdown_no_deeper=tested["portfolio"]["max_drawdown"] >= base["portfolio"]["max_drawdown"],
                 at_least_two_stocks_improve=len(improved) >= 2)
    sources = [*paths, BASELINE, Path(previous.__file__), BASE / "round15/engine.py",
               HERE.parent / "engine.py", HERE.parent / "PROTOCOL.md", Path(__file__).resolve()]
    lock = dict(challenger=challenger, selected=challenger if all(gates.values()) else 0,
                fit_year=2024, gate_year=2025, stocks=list(frames),
                initial_per_stock=initial, initial_portfolio=total_initial,
                input_date_range=["2023-12-01", "2025-12-31"],
                trading_years=list(previous.YEARS), slip=SLIP, overseas_alert=False,
                selection_order=["2024 higher net return", "2024 shallower drawdown", "5-day window"],
                gates=gates, improved_codes=improved, annual=annual, round15_reconciliation=reconciliation,
                sha256={path.relative_to(BASE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sources})

    ledger.to_csv(HERE / "accounts.csv", index=False)
    pd.DataFrame(stock_rows).to_csv(HERE / "stocks.csv", index=False)
    portfolio_table = pd.DataFrame(portfolio_rows)
    portfolio_table.to_csv(HERE / "portfolio.csv", index=False)
    (HERE / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(portfolio_table.drop(columns="final_shares").round(6).to_string(index=False))
    print(json.dumps(dict(challenger=challenger, selected=lock["selected"], gates=gates, improved=improved)))


if __name__ == "__main__":
    main()
