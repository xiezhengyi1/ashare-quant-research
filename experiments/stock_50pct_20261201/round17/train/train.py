"""Select the exit using four historical accounts, independent of the 2026 replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...round15.train import train as prior
from ..engine import add_atr, simulate

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OHLC = ["high", "low", "close", "prev_close"]
RULES = ("fixed", "low3", "atr2", "atr3")


def warmup():
    archive = BASE / "data_audit/train_csi800_2023_2025"
    calendar = archive / "calendars/day.txt"
    dates = pd.read_csv(calendar, header=None, names=["date"], parse_dates=["date"])
    assert dates.date.max() == pd.Timestamp("2025-12-31")
    paths = [calendar]
    prices = dates.set_index("date")
    for field in ("high", "low", "close", "factor"):
        path = archive / f"features/sz300308/{field}.day.bin"
        paths.append(path)
        values = np.fromfile(path, dtype="<f4")
        assert values[0] == 0 and len(values) == len(dates) + 1
        prices[field] = values[1:].astype(float)
    prices["prev_close"] = prices.close.shift().div(prices.factor).round(2)
    for field in ("high", "low", "close"):
        prices[field] = prices[field].div(prices.factor).round(2)
    dec = prices.loc["2023-12"]
    np.testing.assert_array_equal(dec.prev_close, prices.close.shift().loc[dec.index])
    panels = {"300308": dec[OHLC]}
    peers = prior.read(prior.PEER / "daily.csv", dtype={"code": str}).set_index("date")
    for code, group in peers.loc["2023-12"].groupby("code"):
        panels[code] = group[OHLC]
    return panels, paths


def reconcile(ledger, reference):
    keys = ["year", "code", "date"]
    historic = prior.read(reference, dtype={"code": str})
    for rule, window in (("fixed", 0), ("low3", 3)):
        seen = ledger[ledger.rule.eq(rule)].set_index(keys).sort_index()
        expected = historic[historic.window.eq(window)].set_index(keys).sort_index()
        assert seen.index.equals(expected.index)
        np.testing.assert_array_equal(seen[["order", "shares"]], expected[["order", "shares"]])
        amounts = ["cash", "nav", "dividend", "costs", "tax"]
        np.testing.assert_allclose(seen[amounts], expected[amounts], atol=1e-7, rtol=0)


def main():
    frames, paths = prior.load()
    history, extra_paths = warmup()
    books = []
    for code, frame in frames.items():
        assert history[code].index.max() < frame.index.min()
        daily = pd.concat([history[code], frame[OHLC]])
        frame = frame.join(add_atr(daily).loc[frame.index, "atr_fraction"])
        assert frame.atr_fraction.notna().all()
        for year in prior.YEARS:
            for rule in RULES:
                book = simulate(code, frame.loc[str(year)], rule, initial=prior.INITIAL)
                books.append(book.assign(year=year, rule=rule, model=f"{year}_{rule}"))
    ledger = pd.concat(books, ignore_index=True)
    baseline = BASE / "round16/train/accounts.csv"
    reconcile(ledger, baseline)
    portfolios, stocks = [], []
    for (year, rule), group in ledger.groupby(["year", "rule"], sort=False):
        portfolios.append(dict(year=year, rule=rule, **prior.metrics(group, len(frames) * prior.INITIAL)))
        for code, book in group.groupby("code"):
            stocks.append(dict(year=year, rule=rule, code=code, **prior.metrics(book, prior.INITIAL)))
    annual = pd.DataFrame(portfolios).set_index(["year", "rule"])
    detail = pd.DataFrame(stocks).set_index(["year", "rule", "code"])
    challenger = max(("atr2", "atr3"), key=lambda rule: (
        annual.at[(2024, rule), "net_return"], annual.at[(2024, rule), "max_drawdown"], rule == "atr3"))
    tested, fixed = annual.loc[(2025, challenger)], annual.loc[(2025, "fixed")]
    improvement = detail.loc[(2025, challenger), "net_return"] > detail.loc[(2025, "fixed"), "net_return"]
    improved = improvement.index[improvement].tolist()
    gates = dict(higher_net_return=bool(tested.net_return > fixed.net_return),
                 drawdown_no_deeper=bool(tested.max_drawdown >= fixed.max_drawdown),
                 at_least_two_stocks_improve=len(improved) >= 2)
    inputs = [*paths, *extra_paths, baseline, Path(prior.__file__), BASE / "round15/engine.py",
              HERE.parent / "protocol.md", HERE.parent / "engine.py", Path(__file__)]
    lock = dict(challenger=challenger, selected=challenger if all(gates.values()) else "fixed",
                fit_year=2024, gate_year=2025, gates=gates, improved_codes=improved,
                reconciled_rules=["fixed", "low3"], initial_per_stock=prior.INITIAL,
                sha256={path.resolve().relative_to(BASE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in inputs})
    ledger.to_csv(HERE / "accounts.csv", index=False)
    annual.to_csv(HERE / "portfolio.csv")
    detail.to_csv(HERE / "stocks.csv")
    (HERE / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(annual[["net_return", "max_drawdown", "buys", "sells"]].to_string())
    print(lock["challenger"], lock["selected"], gates, improved)


if __name__ == "__main__":
    main()
