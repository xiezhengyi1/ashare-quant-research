"""Cross-check executed orders and count otherwise valid entries below one lot."""
import argparse
import json

import numpy as np
import pandas as pd

from .freeze import HERE
from .replay import verify_files


def main(stage):
    out = HERE / stage
    verify_files(json.loads((out / "inputs.json").read_bytes()))
    ledger = pd.read_csv(out / "accounts.csv", dtype={"code": str}, parse_dates=["date"])
    primary = ledger[ledger.rule.eq("atr2")]
    checks = []
    for code, records in primary.groupby("code"):
        panel = pd.read_csv(HERE / "data" / stage / f"{code}.csv", parse_dates=["date"]).set_index("date")
        adj = panel.close.div(panel.prev_close).cumprod()
        trend = adj.rolling(5).mean().shift().gt(adj.rolling(20).mean().shift())
        for year, rows in records.groupby("year"):
            book = rows.set_index("date")
            day = panel.loc[book.index]
            held = book.shares.shift(fill_value=0)
            available = book.cash.shift(fill_value=20_000.)
            opportunity = (held.eq(0) & day.tradable.eq(1) & trend.loc[book.index]
                           & day.open.lt(day.prev_close) & day.confirm.gt(day.open) & day.volume.gt(0)
                           & day.fill.lt(day[["prev_close", "limit_up"]].min(axis=1)))
            affordable = (available - 5).ge(100 * day.prev_close * 1.00051)
            np.testing.assert_array_equal(book.order.gt(0), opportunity & affordable)
            sells = book.order.lt(0)
            assert (day.fill[sells] > day.limit_down[sells]).all()
            orders = book.order.ne(0)
            participation = book.order[orders].abs() / day.volume[orders]
            assert participation.le(1).all(), (code, year, "fill exceeds five-minute volume")
            distributions = pd.read_csv(HERE / "data" / stage / "source" / f"{code}_dividends.csv",
                                        dtype={"dividOperateDate": str})
            bonus = pd.to_numeric(distributions.dividStocksPs).fillna(0).gt(0)
            bonus_dates = pd.to_datetime(distributions.loc[bonus, "dividOperateDate"])
            # The source engine taxes cash distributions only. Check every tested account
            # was flat on the record date when a taxable bonus stock was issued.
            for _, other in ledger[(ledger.year.eq(year)) & (ledger.code.eq(code))].groupby("model"):
                prior_shares = other.set_index("date").shares.shift(fill_value=0)
                assert prior_shares.loc[prior_shares.index.intersection(bonus_dates)].eq(0).all(), (code, year)
            checks.append(dict(code=code, year=year, flat_entry_opportunities=opportunity.sum(),
                               too_expensive=(opportunity & ~affordable).sum(), buys=book.order.gt(0).sum(),
                               max_order_share_of_bar=participation.max(),
                               holding_days=book.shares.gt(0).sum(),
                               mean_stock_value=(book.shares * day.close).mean()))
    table = pd.DataFrame(checks)
    table.to_csv(out / "execution_checks.csv", index=False)
    print(table.groupby("year").agg({"flat_entry_opportunities":"sum", "too_expensive":"sum",
                                     "buys":"sum", "max_order_share_of_bar":"max"}).to_string())


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["train", "test"])
    main(arg.parse_args().stage)
