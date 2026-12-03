"""A passive comparison for the ten frozen sleeves; reinvest no dividends."""
import json

import pandas as pd

from ..round15.train.train import metrics
from .freeze import HERE
from .replay import verify_files


def main():
    verify_files(json.loads((HERE / "test/inputs.json").read_bytes()))
    design = json.loads((HERE / "design.json").read_bytes())
    initial = design["initial_cash"] / len(design["stocks"])
    books = []
    for code in design["stocks"]:
        daily = pd.read_csv(HERE / "data/test" / f"{code}.csv", parse_dates=["date"])
        cash, shares = initial, 0
        for b in daily[daily.date.between(*design["test"])].itertuples():
            dividend = b.cash_dividend_per_share * shares
            cash += dividend
            shares += round(shares * (b.share_multiplier - 1))
            qty, cost = 0, 0.
            if shares == 0 and b.tradable and b.volume > 0 and b.fill < b.limit_up:
                qty = int((cash - 5) / (100 * b.limit_up * 1.00051)) * 100
                if qty:
                    cost = 5 + qty * b.fill * .00051
                    shares += qty
                    cash -= qty * b.fill + cost
            books.append(dict(code=code, date=b.date, shares=shares, order=qty, cash=cash,
                              costs=cost, tax=0, dividend=dividend, nav=cash + shares * b.close))
    ledger = pd.DataFrame(books)
    stats = metrics(ledger, design["initial_cash"])
    ledger.to_csv(HERE / "test/passive_accounts.csv", index=False)
    print({key: stats[key] for key in ["final", "net_return", "max_drawdown", "costs", "buys", "dividends"]})


if __name__ == "__main__":
    main()
