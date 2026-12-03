"""Attribute shared-account orders to the sleeve due to rebalance."""

import itertools

import pandas as pd

from .stability_separate_sleeves_v27 import FAMILIES, OUT, Rule
from .stability_separate_sleeves_v27 import books_to_run, by_fold, features, inputs, replay


def compare():
    bars, events, _ = inputs("train")
    info = features(bars, events)
    rows = []
    for fold, span, score in by_fold(info):
        dates = bars.loc[slice(*span)].index
        for family, slots, budget in itertools.product(FAMILIES, (1, 2), (.22, .35)):
            rule = Rule("separate", family, slots, budget)
            for phase in rule.entry.phases:
                master, (a, b) = books_to_run(score[family], *info[3:], dates, rule, phase)
                shared = replay(bars, events, master, "base")[0]["trades"]
                first = a.notna().any(axis=1).shift(fill_value=False)
                maintains_a, maintains_b = (s.ffill().gt(0).shift(fill_value=False) for s in (a, b))
                for line in shared.itertuples():
                    day = pd.Timestamp(line.date)
                    inactive = maintains_b if first.loc[day] else maintains_a
                    rows.append(dict(family=family, slots=slots, budget=budget, fold=fold, phase=phase,
                                     date=line.date, code=line.code, fee=line.fee,
                                     other_sleeve=bool(inactive.at[day, line.code])))
    trace = pd.DataFrame(rows)
    trace.to_csv(OUT/"train_shared_order_attribution.csv", index=False)
    funded = trace.loc[trace.other_sleeve]
    print("Shared-account orders:", len(trace), "of which resize the other sleeve:", len(funded))
    ranks = pd.read_csv(OUT/"training_runs.csv")
    separate = ranks.loc[ranks.accounting.eq("separate")&ranks.case.eq("base")].copy()
    separate["fee_change"] = separate.costs-separate.costs_shared
    separate["order_change"] = separate.orders-separate.orders_shared
    print(separate.groupby("family")[["fee_change","order_change","net_edge_shared"]].median().round(4).to_string())


if __name__ == "__main__":
    compare()
