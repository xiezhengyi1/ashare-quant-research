"""Compare financing signals to similar ETFs inside training only."""

import itertools

import numpy as np
import pandas as pd

from .stability_margin_v20 import FOLDS, LAGS, OUT, inputs, load, predictors


def compare():
    bars, events, _ = inputs("train")
    features, correlation, _, _, opening = predictors(bars, events, load("train"))
    names = opening.columns.to_numpy()
    rows = []
    for lag, (fold, span), horizon in itertools.product(LAGS, FOLDS.items(), (5, 10)):
        model = features[lag]
        price = model["price_control"]
        stamps = opening.loc[slice(*span)].index
        measures = {"high_pressure": (model["financing_pressure"] - .65*price)/.35,
                    "high_crowding": 1 - (model["low_crowding"] - .65*price)/.35}
        for stamp in stamps[:-horizon-1:horizon+1]:
            day = opening.index.get_loc(stamp)
            values = opening.iloc[day+1:day+horizon+2].to_numpy()
            performance = values / values[0] - 1
            terminal = performance[-1]
            comparable = np.isfinite(terminal)
            open_loss = np.full(len(names), np.nan)
            open_loss[comparable] = np.nanmin(performance[:, comparable], axis=0)
            momentum = price.loc[stamp].to_numpy()
            corr = correlation[day]
            for key, table in measures.items():
                signal = table.loc[stamp].to_numpy()
                neutral = (signal >= .35) & (signal <= .65)
                selected = []
                for j in np.flatnonzero(signal >= .75):
                    if np.any(corr[j, selected] >= .90):
                        continue
                    matches = neutral & (corr[j] >= .70) & (np.abs(momentum[j]-momentum) <= .20)
                    if not matches.any():
                        continue
                    k = int(np.argmax(np.where(matches, corr[j], -1)))
                    selected.append(j)
                    rows.append(dict(fold=fold, lag=lag, horizon=horizon, signal=key, date=stamp,
                                     scored=names[j], neutral=names[k], correlation=corr[j, k],
                                     next_open_edge=terminal[j]-terminal[k],
                                     opening_loss_edge=open_loss[j]-open_loss[k]))
    events = pd.DataFrame(rows)
    events.to_csv(OUT / "train_matched_financing_events.csv", index=False)
    keys = ["signal", "fold", "lag", "horizon"]
    dates = events.groupby([*keys, "date"]).agg(pairs=("scored", "size"), usable=("next_open_edge", "count"),
        return_edge=("next_open_edge", "median"), loss_edge=("opening_loss_edge", "median"))
    summary = dates.groupby(keys).agg(dates=("pairs", "size"), pairs=("pairs", "sum"), usable=("usable", "sum"),
        return_edge=("return_edge", "median"), loss_edge=("loss_edge", "median"))
    summary.to_csv(OUT / "train_matched_financing_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    compare()
