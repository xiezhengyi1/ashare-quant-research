"""Attribute delayed ETF discount changes and next-open returns in training."""

import numpy as np
import pandas as pd

from .backtest import BASE
from .stability import FOLDS
from .stability_nav_rotation_v15 import LAGS, OUT, inputs, linked_valuation, model, nav_inputs
from .stability_v3 import indicators


def compare():
    bars, events, _ = inputs("train")
    nav = nav_inputs("train", bars)
    _, basis, _ = linked_valuation(bars, events, nav)
    scores, correlations, _ = model(bars, events)
    _, _, _, opening = indicators(bars, events)
    relative = basis - basis.shift().rolling(63, min_periods=45).median()
    codes = basis.columns
    capital = 47_500
    slip = BASE.slippage_bps / 10_000
    rows = []
    for lag in LAGS:
        signal = relative.shift(lag).where(scores["momentum"].notna())
        ranks = signal.rank(axis=1, pct=True)
        for fold, span in FOLDS.items():
            dates = basis.loc[slice(*span)].index
            for horizon in (8, 20):
                for day in dates[:-horizon-1:horizon+1]:
                    i = basis.index.get_loc(day)
                    close = (i-lag, i, i+horizon)
                    prices = opening.iloc[[i+1, i+horizon+1]].to_numpy()
                    gross = prices[1] / prices[0]
                    net = (1 - BASE.min_cost/capital)*gross*(1-slip)/(1+slip) - BASE.min_cost/capital - 1
                    path = basis.iloc[list(close)].to_numpy()
                    corr = correlations[i]
                    rank = ranks.loc[day]
                    neutral = rank.between(.35, .65).to_numpy()
                    discounted = signal.loc[day].loc[rank.le(.25) & signal.loc[day].lt(0)]
                    chosen = []
                    for j in codes.get_indexer(discounted.sort_values().index):
                        if np.any(corr[j, chosen] >= .90):
                            continue
                        matches = neutral & (corr[j] >= .75)
                        if not matches.any():
                            continue
                        k = int(np.argmax(np.where(matches, corr[j], -1.)))
                        chosen.append(j)
                        spread = path[:, j] - path[:, k]
                        rows.append(dict(fold=fold, lag=lag, horizon=horizon, date=day,
                                         discounted=codes[j], neutral=codes[k], corr=corr[j, k],
                                         spread_at_valuation=spread[0],
                                         closure_through_signal=spread[1]-spread[0],
                                         closure_after_signal=spread[2]-spread[1],
                                         discounted_net=net[j], neutral_net=net[k],
                                         net_edge=net[j]-net[k]))
    events = pd.DataFrame(rows)
    events.to_csv(OUT / "train_basis_timing_events.csv", index=False)
    by_date = events.groupby(["fold", "lag", "horizon", "date"]).agg(
        pairs=("discounted", "size"), executable=("net_edge", "count"),
        spread=("spread_at_valuation", "median"),
        closure_before=("closure_through_signal", "median"),
        closure_after=("closure_after_signal", "median"),
        discounted_net=("discounted_net", "median"), net_edge=("net_edge", "median"))
    report = by_date.groupby(level=["fold", "lag", "horizon"]).agg(
        dates=("pairs", "size"), pairs=("pairs", "sum"), executable=("executable", "sum"),
        spread=("spread", "median"), closure_before=("closure_before", "median"),
        closure_after=("closure_after", "median"), discounted_net=("discounted_net", "median"),
        net_edge=("net_edge", "median"))
    report.to_csv(OUT / "train_basis_timing_summary.csv")
    print(report.round(4).to_string())


if __name__ == "__main__":
    compare()
