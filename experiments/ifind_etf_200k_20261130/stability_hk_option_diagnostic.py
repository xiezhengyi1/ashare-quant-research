"""Check whether the aligned volatility ranks anticipate future HK variance."""

import numpy as np
import pandas as pd

from .stability_hk_option_v24 import FOLDS, OUT, VARIANTS, inputs, known, load, measures


def compare():
    bars, _, _ = inputs("train")
    spot = load("train")
    returns, states = measures(spot)
    trace = known(states, bars.index)
    rows = []
    for fold, span in FOLDS.items():
        overlap_until = -1
        for date, values in trace.loc[slice(*span)].dropna().iterrows():
            start = int(spot.index.searchsorted(date, side="right"))
            end = start + 10
            if start < overlap_until or end >= len(spot) or spot.index[end] > pd.Timestamp(span[1]):
                continue
            observed = returns.iloc[start+1:end+1].std().mean()*np.sqrt(252)
            rows.append(dict(fold=fold, date=date, last_input=values.hk_date, hk_from=spot.index[start],
                             hk_until=spot.index[end], future_vol=observed, **{k: values[k] for k in VARIANTS}))
            overlap_until = end
    events = pd.DataFrame(rows)
    events.to_csv(OUT/"train_forward_volatility_windows.csv", index=False)
    details = []
    for fold, group in events.groupby("fold"):
        ranks = group[[*VARIANTS, "future_vol"]].rank()
        details.append(dict(fold=fold, windows=len(group), **{key: ranks[key].corr(ranks.future_vol) for key in VARIANTS}))
    result = pd.DataFrame(details)
    result.to_csv(OUT/"train_forward_volatility_rank_ic.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    compare()
