"""Audit how often Hong Kong factor variance affects the ETF position size."""

import itertools

import pandas as pd

from .stability_hk_covariance_v25 import FOLDS, OUT, SHARES, Rule
from .stability_hk_covariance_v25 import inputs, load, prepare, schedule, sizing


def compare():
    bars, events, _ = inputs("train")
    info = prepare(bars, events, load("train"))
    score, corr, vol, traces, _ = info
    rows = []
    for signal, period, budget, (fold, span) in itertools.product(
            ("persistent_extension", "acceleration"), (12, 20), (.22, .32), FOLDS.items()):
        dates = bars.loc[slice(*span)].index
        initial = Rule(signal, "original", period, budget)
        for phase in initial.entry.phases:
            raw = schedule(score[signal], corr, vol, dates, initial.entry, phase)
            live = raw.loc[raw.gt(0).any(axis=1)]
            first = live.sum(axis=1)
            for name in tuple(SHARES)[1:]:
                rebalance = sizing(raw, info, Rule(signal, name, period, budget)).loc[live.index]
                assert rebalance.gt(0).equals(live.gt(0))
                delta = rebalance.sum(axis=1) - first
                for stamp, shift in delta.items():
                    rows.append(dict(signal=signal, method=name, period=period, budget=budget,
                                     fold=fold, phase=phase, date=stamp,
                                     hk_date=traces.at[stamp, "hk_date"], prior_gross=first.loc[stamp],
                                     gross_change=shift))
    evidence = pd.DataFrame(rows)
    evidence.to_csv(OUT/"train_sizing_changes.csv", index=False)
    by_method = evidence.groupby("method").gross_change.agg(
        plans="size", changed=lambda a: a.abs().gt(1e-10).sum(),
        at_least_five_pp=lambda a: a.abs().ge(.05).sum(), max_change=lambda a: a.abs().max())
    print(by_method.round(4).to_string())


if __name__ == "__main__":
    compare()
