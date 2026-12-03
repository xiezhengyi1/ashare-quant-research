"""Compare pre-2026 premium-warning episodes to similar quiet days in the same ETF."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_basis_v6 import basis_panel
from .stability_notice_train import OUT
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS
from .stability_v3 import indicators


def main():
    bars, events = load("train",TRAIN_SPLITS)
    _, _, returns, opening = indicators(bars,events)
    basis = basis_panel("train").reindex(bars.index).shift()
    notices = pd.read_csv(OUT/"sse_notices_2024_2025.csv",parse_dates=["published"])
    assert notices.published.between("2024-01-01","2025-12-31").all()
    dates = bars.index
    warnings = pd.DataFrame(False,index=dates,columns=basis.columns)
    for notice in notices.loc[notices.premium_warning].itertuples():
        usable = dates.searchsorted(notice.published,side="right")
        if usable < len(dates):
            warnings.loc[dates[usable],notice.code] = True
    recent = warnings.rolling(5, min_periods=5).sum().shift()
    prior_trend = returns.rolling(21).sum()
    market_groups = pd.Series(ASSETS)
    rows = []
    for horizon in (5,10):
        for fold,span in FOLDS.items():
            area = opening.loc[slice(*span)]
            move = area.shift(-horizon-1) / area.shift(-1) - 1
            market = move.T.groupby(market_groups).median().T.median(axis=1)
            residual = move.sub(market,axis=0)
            for code in basis:
                p = basis[code]
                trend = prior_trend[code]
                flags = warnings.loc[area.index,code]
                quiet_yesterday = recent.loc[area.index,code].eq(0)
                observed = p.loc[area.index].notna() & trend.loc[area.index].notna() & residual[code].notna()
                quiet = quiet_yesterday & ~flags & observed
                events_only = flags & quiet_yesterday & observed
                used = []
                for event in area.index[events_only]:
                    i = dates.get_loc(event)
                    if any(abs(i-other) <= horizon for other in used):
                        continue
                    before = dates[max(0,i-80):i-horizon-1]
                    controls = before.intersection(area.index[quiet])
                    times = dates.get_indexer(controls)
                    if used:
                        controls = controls[(np.abs(times[:,None] - np.asarray(used)) > horizon).all(axis=1)]
                    distance = (p.loc[controls]-p[event]).abs()
                    change = (trend.loc[controls]-trend[event]).abs()
                    closeness = (distance/.02 + change/.06).where(distance.le(.02) & change.le(.06)).dropna()
                    if closeness.empty:
                        continue
                    match = closeness.idxmin()
                    rows.append(dict(horizon=horizon,fold=fold,code=code,event=event,control=match,
                                     event_basis=p[event],control_basis=p[match],trend_gap=change[match],
                                     event_return=move.at[event,code],control_return=move.at[match,code],
                                     difference=residual.at[event,code]-residual.at[match,code]))
                    used.extend((i,dates.get_loc(match)))
    matched = pd.DataFrame(rows)
    matched.to_csv(OUT/"matched_warnings.csv",index=False)
    summary = matched.groupby(["horizon","fold"]).difference.agg(
        matches="size",median="median",mean="mean",positive=lambda x:x.gt(0).mean())
    summary.to_csv(OUT/"matched_warnings_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
