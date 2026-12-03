"""Measure factor ranking on non-overlapping pre-2026 forward windows."""

import pandas as pd

from .stability import FOLDS
from .stability_v2 import TRAIN_SPLITS, features, load
from .stability_v2_data import ASSETS, ROOT


def main():
    bars, actions = load("train", TRAIN_SPLITS)
    factors, _ = features(bars, actions)
    close = bars["close"].ffill()
    split = close*0+1
    cash = close*0
    for event in actions["dividends"]:
        cash.loc[event["ex_date"],event["code"]] += event["per_share"]
    for event in actions["splits"]:
        split.loc[event["date"],event["code"]] = event["ratio"]
    total = ((close+cash)*split/close.shift()).fillna(1).cumprod().where(close.notna())
    records = []
    for fold, bounds in FOLDS.items():
        segment = total.loc[slice(*bounds)]
        for horizon in (5,10,20):
            future = segment.shift(-horizon-1)/segment.shift(-1)-1
            for phase in (0,horizon//2):
                for day in segment.index[phase:-horizon-1:horizon]:
                    for name,signal in factors.items():
                        pairs = pd.concat([signal.loc[day].rename("score"),future.loc[day].rename("future")],axis=1).dropna()
                        pairs["group"] = pairs.index.map(ASSETS)
                        ranked = pairs.sort_values("score",ascending=False,kind="stable").drop_duplicates("group")
                        if len(ranked) < 4:
                            continue
                        third = max(1,len(ranked)//3)
                        records.append(dict(fold=fold,horizon=horizon,phase=phase,date=day,factor=name,
                                            groups=len(ranked),
                                            rank_ic=ranked.score.rank().corr(ranked.future.rank()),
                                            top_minus_bottom=ranked.future.iloc[:third].mean()-ranked.future.iloc[-third:].mean()))
    daily = pd.DataFrame(records)
    daily.to_csv(ROOT/"training_factor_diagnostic_daily.csv",index=False)
    # Phases overlap one another; summarize each then compare medians across phase/fold samples.
    by_fold = daily.groupby(["factor","horizon","fold","phase"]).agg(
        windows=("date","size"),rank_ic=("rank_ic","mean"),
        spread=("top_minus_bottom","mean"))
    by_fold.to_csv(ROOT/"training_factor_diagnostic_by_fold.csv")
    summary = by_fold.groupby(["factor","horizon"]).agg(
        median_ic=("rank_ic","median"),worst_ic=("rank_ic","min"),
        median_spread=("spread","median"),positive_share=("spread",lambda x:x.gt(0).mean()))
    summary.to_csv(ROOT/"training_factor_diagnostic.csv")
    print(summary.round(4).to_string())


if __name__=="__main__":
    main()
