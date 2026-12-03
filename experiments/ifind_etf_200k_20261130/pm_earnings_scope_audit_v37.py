"""Measure disclosure-pilot coverage against point-in-time ETF holdings."""

import json
from pathlib import Path

import pandas as pd

from .pm_normalized_earnings_v37 import research_universe
from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs


OUT = ARCHIVE.parent / "holdings_earnings_scope_v37"


def main():
    root = Path(__file__).resolve().parents[2]
    sector_file = ARCHIVE.parent/"sector_holdings_v37/reported_holdings.csv"
    broad_file = ARCHIVE.parent/"earnings_holdings_v37/training_reported_stock_holdings.csv"
    membership = root/"data/qlib/cn_data_v2/instruments/csi500_pit.txt"
    sample = {code[-6:] for code in research_universe(membership)}
    sector = pd.read_csv(sector_file, dtype={"security_code":str}).rename(columns={"fund_nav_weight":"weight"})
    broad = pd.read_csv(broad_file, dtype={"security_code":str}).query("group == 'index'").rename(
        columns={"period":"vintage", "usable_signal_date":"first_signal", "nav_weight":"weight"})
    columns = ["fund", "vintage", "holdings_as_of", "disclosed_on", "first_signal", "security_code", "weight"]
    positions = pd.concat([sector[columns], broad[columns]], ignore_index=True)
    assert positions.fund.nunique() == 10 and positions.disclosed_on.le(TRAIN_END).all()
    assert positions.first_signal.gt(positions.disclosed_on).all() and positions.weight.gt(0).all()
    assert not positions.duplicated(["fund", "vintage", "security_code"]).any()
    assert positions.groupby(["fund", "vintage"]).first_signal.nunique().eq(1).all()
    snapshots = positions.groupby(["fund", "vintage", "first_signal"], as_index=False).weight.sum()
    queried = positions.loc[positions.security_code.isin(sample)].groupby(["fund", "vintage"]).weight.sum()
    snapshots = snapshots.merge(queried.rename("pilot_weight"), on=["fund", "vintage"], how="left", validate="one_to_one")
    # A report's holding codes provide the denominator. No sampled code in a report means zero coverage.
    snapshots["pilot_share_of_reported_stock_weight"] = snapshots.pilot_weight.fillna(0)/snapshots.weight
    bars, _, _ = inputs("train")
    rows = []
    for fund, dates in snapshots.groupby("fund"):
        stats = dates.sort_values("first_signal")
        available = pd.to_datetime(stats.first_signal).to_numpy()
        for fold, span in FOLDS.items():
            market = bars["close"].loc[slice(*span), fund].dropna()
            selected = available.searchsorted(market.index.to_numpy(), side="right")-1
            assert (selected>=0).all()
            fractions = stats.pilot_share_of_reported_stock_weight.to_numpy()[selected]
            rows.append(dict(fold=fold, fund=fund, covered_sessions=len(market),
                             median_pilot_share=float(pd.Series(fractions).median()),
                             maximum_pilot_share=float(max(fractions)),
                             sessions_meeting_90pct=int((fractions>=.90).sum())))

    universe = positions.groupby("security_code").agg(first_disclosed_signal=("first_signal", "min"),
                                                     funds=("fund", "nunique")).reset_index()
    is_hs = universe.security_code.str.startswith(("0", "3", "6"))
    universe["forecasts_pilot_scope"] = universe.security_code.isin(sample)
    universe["market"] = universe.security_code.str[0].map({"0":"SZ", "3":"SZ", "6":"SH"}).where(is_hs, "OTHER")
    OUT.mkdir(exist_ok=True)
    files = (OUT/"stock_universe_train.csv", OUT/"pilot_scope_by_snapshot.csv", OUT/"pilot_scope_by_fold.csv")
    for file, frame in zip(files, (universe, snapshots, pd.DataFrame(rows))):
        frame.to_csv(file, index=False)
    result = dict(funds=positions.fund.nunique(), snapshots=len(snapshots), reported_rows=len(positions),
                  distinct_stocks=len(universe), pilot_stocks=len(sample), matched_pilot_stocks=int(universe.forecasts_pilot_scope.sum()),
                  maximum_pilot_share=float(snapshots.pilot_share_of_reported_stock_weight.max()),
                  covered_fund_days=int(sum(row["covered_sessions"] for row in rows)),
                  fund_days_meeting_90pct=int(sum(row["sessions_meeting_90pct"] for row in rows)),
                  inputs={p.relative_to(root).as_posix():digest(p) for p in
                          (sector_file, broad_file, membership, ARCHIVE/"train_bars.csv", Path(__file__).resolve())},
                  outputs={p.name:digest(p) for p in files})
    (OUT/"manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k:v for k,v in result.items() if k not in ("inputs", "outputs")})


if __name__ == "__main__":
    main()
