"""Locate training risk in the expanded archive without reading 2026 data."""

import numpy as np
import pandas as pd

from .backtest import CAPITAL
from .stability import FOLDS
from .stability_broad_v7 import signals
from .stability_new_listings_v12 import OUT, Rule, inputs, model, replay, schedule


def main():
    bars,events,new = inputs("train")
    score,similarity,sigma = model(bars,events)
    equity = [c for c in bars["close"] if not c.startswith(("511","551","518","15998"))]
    local = bars.loc[:,bars.columns.get_level_values(1).isin(equity)]
    local_events = {k:[e for e in a if e["code"] in equity] for k,a in events.items()}
    _,breadth,_ = signals(local,local_events)
    known = pd.cut(breadth.shift(),[-np.inf,.40,.60,np.inf],labels=("under_40","40_to_60","above_60"))
    ranks = pd.read_csv(OUT/"training_ranking.csv")
    named = {"lower_quartile":ranks.iloc[0],"median":ranks.nlargest(1,"median_return").iloc[0]}
    daily_rows,usage = [],[]
    for label,record in named.items():
        rule = Rule(**{k:record[k].item() if isinstance(record[k],np.generic) else record[k] for k in Rule.__annotations__})
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                weights = schedule(score[rule.signal],similarity,sigma,dates,rule,phase)
                book,_,marks,_,_ = replay(bars,events,weights,"base")
                nav = book["daily"].nav
                nav.index = pd.to_datetime(nav.index)
                previous = nav.shift(fill_value=CAPITAL)
                new_held = marks.columns.intersection(new)
                exposure = (book["positions"][new_held]*marks[new_held]).sum(axis=1)/nav
                usage.append(dict(policy=label,fold=fold,phase=phase,
                                  distinct_new=len(new_held),median_new_exposure=exposure.median(),
                                  peak_new_exposure=exposure.max()))
                daily = pd.DataFrame({"r":np.log(nav/previous),"breadth":known.loc[dates]})
                daily["policy"] = label
                daily["phase"] = phase
                daily["fold"] = fold
                daily_rows.append(daily)
    frame = pd.concat(daily_rows).rename_axis("date")
    frame.to_csv(OUT/"training_market_regime_days.csv")
    outcome = frame.groupby(["policy","fold","breadth"],observed=True).r.agg(days="size",daily_mean="mean")
    outcome.to_csv(OUT/"training_market_regime.csv")
    holdings = pd.DataFrame(usage)
    holdings.to_csv(OUT/"training_new_holdings_usage.csv",index=False)
    print(outcome.round(5).to_string())
    print(holdings.groupby("policy")[["distinct_new","peak_new_exposure"]].agg(["median","max"]).round(4).to_string())


if __name__=="__main__":
    main()
