"""Measure component co-movement and loss-day behavior using training only."""

import itertools

import pandas as pd

from .stability_signal_sleeves_v23 import ANCHORS, FOLDS, OUT, PHASES, SATELLITES
from .stability_signal_sleeves_v23 import compare, component_plans, inputs, inputs_for_plans, replay, risk_cap


def diagnostic():
    bars, actions, _ = inputs("train")
    info = inputs_for_plans(bars, actions)
    _, corr, sigma, _ = info
    rows = []
    for anchor, other, (fold, span), phase in itertools.product(ANCHORS, SATELLITES, FOLDS.items(), PHASES):
        dates = bars.loc[slice(*span)].index
        component = component_plans(info, dates, phase, anchor, other)
        plans = [risk_cap(targets, corr, sigma, .25) for targets in component]
        accounts = [replay(bars, actions, targets, "base")[0]["daily"] for targets in plans]
        rates = pd.DataFrame({tag: ledger.nav.pct_change() for tag, ledger in zip(("a", "b"), accounts)})
        risk_days = rates.a.le(rates.a.quantile(.10))
        rows.append(dict(anchor=anchor, satellite=other, fold=fold, phase=phase,
                         return_correlation=rates.a.corr(rates.b), risk_days=int(risk_days.sum()),
                         mean_satellite_return_on_anchor_loss=rates.loc[risk_days, "b"].mean(),
                         positive_satellite_on_loss=rates.loc[risk_days, "b"].gt(0).mean(),
                         **compare(component)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"train_sleeve_dependence.csv", index=False)
    print(result.groupby("satellite")[["return_correlation", "mean_satellite_return_on_anchor_loss",
        "positive_satellite_on_loss", "both_days", "same_position_days"]].median().round(4).to_string())


if __name__ == "__main__":
    diagnostic()
