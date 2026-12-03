"""Measure fee drag and existing-position turnover on training plans."""

from dataclasses import asdict, replace

import pandas as pd

from .backtest import BASE
from .stability_rebalance_v21 import CASES, FOLDS, OUT, Rule
from .stability_rebalance_v21 import inputs, model, planned, replay, stats


def compare():
    bars, events, _ = inputs("train")
    scores, correlation, volatility = model(bars, events)
    data = pd.read_csv(OUT / "training_runs.csv")
    tested = data.loc[data.case.eq("base") & data.period.eq(12) & data.method.isin(("two", "daily"))]
    CASES["training_no_fee"] = (replace(BASE, min_cost=0, slippage_bps=0), 1)
    rows = []
    for row in tested.itertuples(index=False):
        rule = Rule(*(getattr(row, name) for name in Rule.__annotations__))
        dates = bars.loc[slice(*FOLDS[row.fold])].index
        target = planned(scores[rule.signal], correlation, volatility, dates, rule, row.phase)
        base, *_ = replay(bars, events, target, "base")
        no_fee, *_ = replay(bars, events, target, "training_no_fee")
        paid = stats(base)
        free = stats(no_fee)
        assert abs(row.net_return - paid["net_return"]) < 1e-12 and free["costs"] == 0
        holds = base["positions"]
        previous = holds.shift(fill_value=0)
        traded = base["trades"]
        dates = pd.to_datetime(traded.date)
        retained_orders = sum(previous.at[stamp, code] > 0 and holds.at[stamp, code] > 0
                              for stamp, code in zip(dates, traded.code))
        rows.append(dict(**asdict(rule), fold=row.fold, phase=row.phase,
                         return_baseline=paid["net_return"], return_no_fee=free["net_return"],
                         size_aware_fee_drag=free["net_return"]-paid["net_return"],
                         base_orders=paid["orders"], retained_orders=retained_orders,
                         retained_fraction=retained_orders/paid["orders"]))
    del CASES["training_no_fee"]
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "train_cost_counterfactual.csv", index=False)
    aggregate = result.groupby("method")[["return_baseline", "return_no_fee", "size_aware_fee_drag", "base_orders",
                                          "retained_orders", "retained_fraction"]].median()
    print(aggregate.round(4).to_string())


if __name__ == "__main__":
    compare()
