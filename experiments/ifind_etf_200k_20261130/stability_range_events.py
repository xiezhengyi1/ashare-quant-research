"""Group-matched pre-2026 event study of three traded-range breakout factors."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_range_v5 import ASSETS, OUT, TRAIN_SPLITS, features, indicators, load, ranges


def main():
    bars,events = load("train",TRAIN_SPLITS)
    info = features(bars,events,ranges("train"))
    _,_,_,opening = indicators(bars,events)
    groups = pd.Series(ASSETS)
    rows = []
    for name,filter_ in info["quality"].items():
        for lookback,distance in info["distance"].items():
            candidates = distance.gt(0)&filter_
            for fold,span in FOLDS.items():
                segment = opening.loc[slice(*span)]
                for horizon in (5,10,20):
                    forward = segment.shift(-horizon-1)/segment.shift(-1)-1
                    latest = {}
                    for i,day in enumerate(segment.index[:-horizon-1]):
                        active = forward.loc[day].dropna()
                        for group in sorted(set(groups.loc[active.index])):
                            if group in latest and i-latest[group]<horizon:
                                continue
                            cohort = active.index[groups.loc[active.index].eq(group)]
                            breaks = [code for code in cohort if candidates.at[day,code]]
                            controls = [code for code in cohort if not candidates.at[day,code]
                                        and info["can_enter"].at[day,code]]
                            if not breaks or not controls:
                                continue
                            top = distance.loc[day,breaks].idxmax()
                            relative = float(active[top]-active.loc[controls].median())
                            rows.append(dict(fold=fold,entry=name,lookback=lookback,horizon=horizon,group=group,
                                             date=day,pick=top,controls=len(controls),excess=relative))
                            latest[group] = i
    sample = pd.DataFrame(rows)
    sample.to_csv(OUT/"matched_event_windows.csv",index=False)
    result = sample.groupby(["entry","lookback","horizon","fold"]).agg(
        observations=("excess","size"),median_excess=("excess","median"),
        win_rate=("excess",lambda x:x.gt(0).mean()))
    result.to_csv(OUT/"matched_event_summary.csv")
    print(result.xs(20,level="horizon").round(4).to_string())


if __name__=="__main__":
    main()
