"""Compare the broad rotation factors on nonoverlapping training-only forward windows."""

import pandas as pd

from .stability import FOLDS
from .stability_broad_v7 import OUT, inputs, signals
from .stability_v3 import indicators


def main():
    bars,events = inputs("train")
    scores,_,corr = signals(bars,events)
    _,_,_,open_total = indicators(bars,events)
    liquidity = (bars["close"]*bars["volume"]).rolling(20,min_periods=18).median()
    rows = []
    for fold, span in FOLDS.items():
        segment = open_total.loc[slice(*span)]
        for horizon in (10,20):
            forward = segment.shift(-horizon-1)/segment.shift(-1)-1
            for day in segment.index[:-horizon-1:horizon+1]:
                i = bars.index.get_loc(day)
                for name, panel in scores.items():
                    observed = panel.loc[day].dropna()
                    ordered = liquidity.loc[day,observed.index].sort_values(ascending=False,kind="stable")
                    keep = []
                    for j in panel.columns.get_indexer(ordered.index):
                        if not keep or (corr[i,j,keep]<.95).all():
                            keep.append(j)
                    codes = panel.columns[keep]
                    pool = pd.DataFrame({"signal":observed.loc[codes],"realized":forward.loc[day,codes]}).dropna()
                    if len(pool)<8:
                        continue
                    expected = pool.signal.rank()
                    realized = pool.realized.rank()
                    count = len(pool)//4
                    edge = pool.nlargest(count,"signal").realized.mean()-pool.realized.median()
                    rows.append(dict(name=name,fold=fold,horizon=horizon,day=day,n=len(pool),
                                     correlation=expected.corr(realized),top_quarter_excess=edge))
    windows = pd.DataFrame(rows)
    windows.to_csv(OUT/"training_forward_windows.csv",index=False)
    summary = windows.groupby(["name","horizon","fold"]).agg(
        windows=("day","size"),median_corr=("correlation","median"),
        median_excess=("top_quarter_excess","median"),
        positive=("top_quarter_excess",lambda x:x.gt(0).mean()))
    summary.to_csv(OUT/"training_forward_summary.csv")
    print(summary.xs(20,level="horizon").round(4).to_string())


if __name__ == "__main__":
    main()
