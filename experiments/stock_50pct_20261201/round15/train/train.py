"""Select one fixed entry clock on 2024 and test it on the independent 2025 accounts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..engine import minutes, simulate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
R13 = BASE / "round13/train"
PEER = BASE / "round14/peer"
PEERS = ("000063", "000725", "002281")
YEARS = (2024, 2025)
RULES = ("early", "late", "conditional")
INITIAL = 100_000
END = pd.Timestamp("2025-12-31")


def read(path, **kwargs):
    data = pd.read_csv(path, parse_dates=["date"], **kwargs)
    assert data.date.max() <= END, path
    return data


def load():
    daily_path = R13 / "daily_300308.csv"
    raw_path = R13 / "minute_baostock_sz.300308.csv"
    paths = [daily_path, raw_path]
    daily = read(daily_path).set_index("date")
    daily = daily.rename(columns={"dividend": "cash_dividend_per_share", "multiplier": "share_multiplier"})
    daily["tradable"] = daily.volume.gt(0)
    frames = {"300308": daily.drop(columns="volume").join(minutes(read(raw_path)), validate="one_to_one")}

    daily_path = PEER / "daily.csv"
    dividend_path = PEER / "dividends.csv"
    paths.extend([daily_path, dividend_path])
    daily = read(daily_path, dtype={"code": str})
    dividends = pd.read_csv(dividend_path, parse_dates=["dividOperateDate"])
    assert dividends.dividOperateDate.max() <= END and len(dividends) == 6
    for code in PEERS:
        own = daily.loc[daily.code.eq(code)].set_index("date").sort_index()
        own["tradable"] = own.tradestatus.eq(1)
        index = own.close.div(own.prev_close).cumprod()
        for period in (5, 20):
            own[f"ma{period}"] = index.rolling(period).mean().shift()
        bound = np.where(own.isST.eq(1), .05, .10)
        own["limit_up"] = np.floor(own.prev_close * (1 + bound) * 100 + .5000001) / 100
        own["limit_down"] = np.floor(own.prev_close * (1 - bound) * 100 + .5000001) / 100
        own["share_multiplier"] = 1.
        own["cash_dividend_per_share"] = 0.
        events = dividends.loc[dividends.code.eq(f"sz.{code}")].set_index("dividOperateDate")
        own.loc[events.index, "cash_dividend_per_share"] = events.dividCashPsBeforeTax
        raws = [PEER / f"minute_baostock_sz.{code}_{year}.csv" for year in YEARS]
        paths.extend(raws)
        panel = minutes(pd.concat([read(path) for path in raws], ignore_index=True))
        frames[code] = own.loc["2024":"2025"].drop(columns="volume").join(panel, validate="one_to_one")
    dates = frames["300308"].index
    for frame in frames.values():
        assert frame.index.equals(dates)
        assert frame.loc[frame.tradable, ["confirm", "fill", "vwap30", "confirm2", "fill2"]].notna().all().all()
    return frames, paths


def metrics(book, initial):
    nav = book.groupby("date").nav.sum()
    return dict(final=float(nav.iloc[-1]), net_return=float(nav.iloc[-1] / initial - 1),
                max_drawdown=float((nav / nav.cummax().clip(lower=initial) - 1).min()),
                buys=int(book.order.gt(0).sum()), sells=int(book.order.lt(0).sum()),
                costs=float(book.costs.sum()), tax=float(book.tax.sum()),
                dividends=float(book.dividend.sum()),
                final_shares={code: int(rows.shares.iloc[-1]) for code, rows in book.groupby("code")})


def compare_round13(ledger):
    source = R13 / "minute_ledger.csv"
    reference = read(source).query("model == 'invalidation'").set_index("date")
    base = ledger.query("code == '300308' and rule == 'early'").set_index("date")
    assert reference.index.equals(base.index)
    checks = {}
    for year in YEARS:
        seen, expected = base.loc[str(year)], reference.loc[str(year)]
        np.testing.assert_array_equal(seen[["order", "shares"]], expected[["order", "shares"]])
        columns = ["fill", "costs", "tax", "dividend", "cash", "nav"]
        baseline = expected.rename(columns={"price": "fill", "fee": "costs"})[columns]
        np.testing.assert_allclose(seen[columns], baseline, rtol=0, atol=1e-7)
        checks[str(year)] = dict(dates=len(seen), orders_matched=True,
                                 max_daily_nav_difference=float(seen.nav.sub(expected.nav).abs().max()),
                                 **metrics(seen.reset_index(), INITIAL))
    return source, checks


def main():
    frames, paths = load()
    ledger = pd.concat(
        [simulate(code, frame.loc[str(year)], rule, initial=INITIAL).assign(year=year, rule=rule)
         for year in YEARS for rule in RULES for code, frame in frames.items()],
        ignore_index=True,
    )
    baseline_path, reconciliation = compare_round13(ledger)
    annual = {}
    stock_rows, portfolio_rows = [], []
    for (year, rule), rows in ledger.groupby(["year", "rule"], sort=False):
        portfolio = metrics(rows, INITIAL * len(frames))
        stocks = {code: metrics(book, INITIAL) for code, book in rows.groupby("code")}
        annual.setdefault(str(year), {})[rule] = dict(portfolio=portfolio, stocks=stocks)
        portfolio_rows.append(dict(year=year, rule=rule, **portfolio))
        stock_rows.extend(dict(year=year, rule=rule, code=code, **values) for code, values in stocks.items())

    fit = annual["2024"]
    challenger = max(("late", "conditional"), key=lambda rule: (
        fit[rule]["portfolio"]["net_return"], fit[rule]["portfolio"]["max_drawdown"], rule == "conditional"
    ))
    base, tested = annual["2025"]["early"], annual["2025"][challenger]
    improved = [code for code in frames
                if tested["stocks"][code]["net_return"] > base["stocks"][code]["net_return"]]
    gates = dict(higher_net_return=tested["portfolio"]["net_return"] > base["portfolio"]["net_return"],
                 drawdown_no_deeper=tested["portfolio"]["max_drawdown"] >= base["portfolio"]["max_drawdown"],
                 at_least_two_stocks_improve=len(improved) >= 2)
    lock = dict(challenger=challenger, selected=challenger if all(gates.values()) else "early",
                fit_year=2024, gate_year=2025, stocks=list(frames),
                initial_per_stock=INITIAL, initial_portfolio=INITIAL * len(frames),
                input_date_range=["2023-12-01", "2025-12-31"],
                trading_years=list(YEARS), slip=.0005, overseas_alert=False,
                selection_order=["2024 higher net return", "2024 shallower drawdown", "conditional"],
                gates=gates, improved_codes=improved, annual=annual, round13_reconciliation=reconciliation,
                sha256={path.relative_to(BASE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in [*paths, baseline_path, HERE.parent / "engine.py", Path(__file__).resolve()]})
    ledger.to_csv(HERE / "accounts.csv", index=False)
    pd.DataFrame(stock_rows).to_csv(HERE / "stocks.csv", index=False)
    pd.DataFrame(portfolio_rows).to_csv(HERE / "portfolio.csv", index=False)
    (HERE / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(portfolio_rows).drop(columns="final_shares").round(6).to_string(index=False))
    print(json.dumps(dict(challenger=challenger, selected=lock["selected"], gates=gates, improved=improved)))


if __name__ == "__main__":
    main()
