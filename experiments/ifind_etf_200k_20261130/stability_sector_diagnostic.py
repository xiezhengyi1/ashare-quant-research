"""Test whether expanding breadth improves forward sector ranks in training."""

import pandas as pd

from .stability import FOLDS
from .stability_sector_v10 import OUT, inputs, panel


def main():
    bars,events = inputs("train")
    data = panel(bars,events)
    mapping = data["map"]
    themes = mapping.drop_duplicates("benchmark").set_index("benchmark").sector
    corrected = data["corrected_open"]
    rows = []
    for fold,span in FOLDS.items():
        opens = corrected.loc[slice(*span)]
        for horizon in (10,20):
            forward = opens.shift(-horizon-1)/opens.shift(-1)-1
            futures = forward.T.groupby(mapping.benchmark).median().T
            for day in opens.index[:-horizon-1:horizon+1]:
                leaf = futures.loc[day].where(data["leaves"][21].loc[day].notna())
                realised = leaf.groupby(themes).median()
                ranking = pd.DataFrame({
                    "control":data["score"]["sector_momentum"].loc[day],
                    "expansion":data["score"]["breadth_expansion"].loc[day],
                    "forward":realised,
                }).dropna()
                if len(ranking)<6:
                    continue
                price = ranking.nlargest(2,"control").forward.mean()
                expanded = ranking.nlargest(2,"expansion").forward.mean()
                rows.append(dict(fold=fold,horizon=horizon,day=day,eligible=len(ranking),
                                 level=expanded,control=price,edge=expanded-price))
    samples = pd.DataFrame(rows)
    samples.to_csv(OUT/"training_forward_windows.csv",index=False)
    summary = samples.groupby(["fold","horizon"]).edge.agg(
        windows="size",median="median",wins=lambda x:x.gt(0).sum())
    summary.to_csv(OUT/"training_forward_summary.csv")
    print(summary.round(4).to_string())


if __name__=="__main__":
    main()
