"""Use the same integer-share account for both stock research branches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round2.book import prepare, read_events, run

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
TRAIN = STUDY / "data_audit/train_csi800_2023_2025"
TEST = STUDY / "data_audit/test_csi800_2025_20261130_dolt"


def evaluate(branch, scores_path, exposure_path, test):
    predictions = pd.read_pickle(scores_path)
    exposure = pd.read_csv(exposure_path,parse_dates=["date"]).pivot(index="date",columns="model",values="exposure")
    models = [col for col in predictions.columns if col!="fold"]
    if test:
        lock = json.loads((ROOT/"freeze.json").read_text(encoding="utf-8"))
        assert lock["branch"] == branch and models == [lock["selected"]]
        folds, provider, actions = ["TEST"], TEST, STUDY/"data_audit/eastmoney_ex_dividends_20261130.csv"
    else:
        assert len(models)==4
        folds, provider, actions = ["A","B","C"], TRAIN, STUDY/"round2/data/dividends_2024_2025.csv"
    end = predictions.index.get_level_values("datetime").max()
    assert end == pd.Timestamp("2026-11-30" if test else "2025-12-31")
    market, bench = prepare(provider,end)
    dates = market["eligible"].index
    starts = ["2026-01-01"] if test else ["2024-07-01","2025-01-01","2025-07-01"]
    ends = ["2026-11-30"] if test else ["2024-12-31","2025-06-30","2025-12-31"]
    for fold,first,last in zip(folds,starts,ends):
        actual = predictions.index.get_level_values("datetime")[predictions.fold==fold].unique().sort_values()
        assert actual.equals(dates[(dates>=first)&(dates<=last)]), (branch,fold,"missing signal dates")
    cash, stock = read_events(actions,market["eligible"].columns)
    tables = []
    dest = ROOT / branch / ("test" if test else "books")
    for name in models:
        active_dates = predictions.index.get_level_values("datetime").unique()
        flags = exposure[name].reindex(active_dates)
        assert flags.isin([0,1]).all()
        eligible = market["eligible"].mul(flags.reindex(dates,fill_value=0).astype(bool),axis=0)
        if branch=="fundamental":
            scored = predictions[name].unstack("instrument").reindex_like(eligible)
            eligible = eligible & np.isfinite(scored)
        result = run(predictions,name,{**market,"eligible":eligible},cash,stock,bench,folds,
                     dest/name,"TEST" if test else None)
        tables.append(result)
        print(f"Completed {branch}/{name}",flush=True)
    pd.concat(tables,ignore_index=True).to_csv(dest/"summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("branch",choices=["breadth","fundamental"])
    p.add_argument("scores",type=Path)
    p.add_argument("exposure",type=Path)
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    evaluate(a.branch,a.scores,a.exposure,a.test)
