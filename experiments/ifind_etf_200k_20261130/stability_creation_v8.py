"""Train share-creation signals on exchange snapshots and validate one frozen rule."""

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_v7 import (OUT as MARKET, Rule, allocations, inputs as market_inputs, replay, signals as price_signals,
                                 training_sha as market_sha)
from .stability_sse_share_data import OUT
from .stability_v2_data import ROOT


FLOW_LAG = 2


def inputs(stage):
    market, event_data = market_inputs(stage)
    codes = [c for c in market["close"] if c.endswith(".SH")]
    subset = market.loc[:,market.columns.get_level_values(1).isin(codes)]
    events = {key:[row for row in entries if row["code"] in codes] for key,entries in event_data.items()}
    shares = pd.read_csv(OUT/f"{stage}_shares.csv",parse_dates=["date"])
    assert set(shares.code)<=set(codes) and shares.date.isin(market.index).all()
    shares = shares.pivot(index="date",columns="code",values="shares").reindex(index=market.index,columns=codes)
    return subset,events,shares


def fingerprints():
    src = Path(__file__).resolve()
    root = src.parents[2]
    archive = sorted((OUT/"raw_train").glob("*.json.gz"))
    own = (src,src.with_name("stability_sse_share_data.py"),OUT/"train_shares.csv",OUT/"train_snapshots.csv",*archive)
    assert len(archive)==len(pd.read_csv(OUT/"train_snapshots.csv"))
    return {**market_sha(),**{p.relative_to(root).as_posix():digest(p) for p in own}}


def share_record_date(index, split):
    return index[index.get_loc(split["date"])-1]


def predictors(bars,events,shares):
    scores,breadth,corr = price_signals(bars,events)
    momentum = scores["momentum"]
    ratio = pd.DataFrame(1.,index=shares.index,columns=shares.columns)
    for e in events["splits"]:
        ratio.loc[share_record_date(shares.index,e),e["code"]] = e["ratio"]
    normalized = np.log(shares / ratio.cumprod())
    change = normalized.diff().shift(FLOW_LAG).clip(-.25,.25)
    flow = change.rolling(20).sum()
    persistent = np.sign(change).rolling(20).mean()
    active = momentum.notna() & flow.notna()
    funding_rank = flow.where(active).rank(axis=1,pct=True)
    price_rank = momentum.where(active).rank(axis=1,pct=True)
    centered_flow = funding_rank.sub(funding_rank.mean(axis=1),axis=0)
    centered_price = price_rank.sub(price_rank.mean(axis=1),axis=0)
    sensitivity = (centered_flow*centered_price).sum(axis=1)/centered_price.pow(2).sum(axis=1)
    residual = centered_flow.sub(centered_price.mul(sensitivity,axis=0))
    residual_rank = residual.rank(axis=1,pct=True)
    persistence_rank = persistent.where(active).rank(axis=1,pct=True)
    pullback = (-np.log(bars["close"]).diff(5)).where(active).rank(axis=1,pct=True)
    result = {
        "price": momentum.where(active),
        "flow_persistence": (.50*price_rank + .35*funding_rank + .15*persistence_rank).where(flow.gt(0)),
        "flow_residual": .50*price_rank + .50*residual_rank,
        "inflow_during_pullback": (.35*price_rank + .45*residual_rank + .20*pullback).where(flow.gt(0)),
    }
    return result,breadth,corr


def check_prefix(bars,events,shares,scores,breadth,corr,remove):
    end = str(bars.index[-remove-1].date())
    before = {"splits":[e for e in events["splits"] if e["date"]<=end],
              "dividends":[e for e in events["dividends"] if e["ex_date"]<=end]}
    earlier, market_width, similarity = predictors(bars.iloc[:-remove],before,shares.iloc[:-remove])
    for key in scores:
        pd.testing.assert_frame_equal(scores[key].iloc[:-remove],earlier[key])
    pd.testing.assert_series_equal(breadth.iloc[:-remove],market_width)
    np.testing.assert_array_equal(corr[:-remove],similarity)


def train():
    bars,events,shares = inputs("train")
    scores,breadth,corr = predictors(bars,events,shares)
    check_prefix(bars,events,shares,scores,breadth,corr,47)
    rows = []
    for signal,period,slots,gross in itertools.product(scores,(10,20),(2,3),(.65,.80,.95)):
        rule = Rule(signal,period,slots,gross,False)
        assert len({rule.offsets(phase) for phase in rule.phases})==4
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                targets = allocations(scores[signal],breadth,corr,dates,rule,phase)
                for case in CASES:
                    orderbook,_,_ = replay(bars,events,targets,case)
                    rows.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(orderbook)))
    runs = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    identity = [*fields[1:],"fold","phase","case"]
    control = runs.loc[runs.signal.eq("price"),[*identity,"net_return","max_drawdown"]]
    pair = runs.merge(control,on=identity,validate="many_to_one",suffixes=("","_price"))
    pair["edge"] = pair.net_return-pair.net_return_price
    pair["risk_edge"] = pair.edge+pair.max_drawdown-pair.max_drawdown_price
    summary = pair.groupby(fields,sort=False).agg(
        worst_return=("net_return","min"), worst_drawdown=("max_drawdown","min"),
        q25_return=("net_return",lambda s:s.quantile(.25)), median_return=("net_return","median"),
        risk_edge=("risk_edge","median"), net_edge=("edge","median"))
    by_fold = pair.groupby([*fields,"fold"],sort=False).agg(
        net_edge=("edge","median"),risk_edge=("risk_edge","median"))
    advancing = by_fold.risk_edge.gt(0).groupby(level=fields).sum()
    summary["positive_folds"] = advancing
    summary["training_gate"] = (summary.worst_return.ge(-.05) & summary.worst_drawdown.ge(-.15)
                                & summary.median_return.ge(.05) & summary.risk_edge.gt(0) & advancing.ge(2))
    rank = summary.reset_index().sort_values(
        ["training_gate","q25_return","worst_drawdown","risk_edge"],ascending=False,kind="stable")
    pair.to_csv(OUT/"training_runs.csv",index=False)
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    by_fold.to_csv(OUT/"training_factor_by_fold.csv")
    print(rank.head(12).to_string(index=False),flush=True)
    choice = rank.iloc[0]
    if choice.training_gate:
        rule = Rule(**{k:choice[k].item() if isinstance(choice[k],np.generic) else choice[k] for k in fields})
        with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(locked_at=datetime.now(timezone.utc).isoformat(),training_end=TRAIN_END,
                           phases=rule.phases,cases=list(CASES),rule=asdict(rule),codes=list(shares),
                           sha256=fingerprints()),stream,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==fingerprints()
    assert tuple(lock["phases"])==Rule(**lock["rule"]).phases and lock["cases"]==list(CASES)
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    train_bars,train_events,train_shares = inputs("train")
    new,new_events,new_shares = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and lock["codes"]==list(new_shares)
    bars = pd.concat([train_bars,new])
    events = {k:train_events[k]+new_events[k] for k in train_events}
    shares = pd.concat([train_shares,new_shares])
    scores,breadth,corr = predictors(bars,events,shares)
    check_prefix(bars,events,shares,scores,breadth,corr,19)
    signal = scores[rule.signal]
    rows,audit_log = [],{}
    for phase in rule.phases:
        weights = allocations(signal,breadth,corr,new.index,rule,phase)
        pd.testing.assert_frame_equal(weights.iloc[:-19],allocations(signal.iloc[:-19],breadth.iloc[:-19],
                                                                     corr[:-19],new.index[:-19],rule,phase))
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,cash,splits = replay(bars,events,weights,case)
            rows.append(dict(phase=phase,case=case,**stats(fitted)))
            audit_log[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],cash,splits,CASES[case][0])
            for key in ("daily","positions","trades","dividends"):
                fitted[key].to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
    data = pd.DataFrame(rows)
    primary = data.loc[data.phase.eq(0)&data.case.eq("base")].iloc[0]
    sources = (OUT/"validation_shares.csv",OUT/"validation_snapshots.csv",MARKET/"validation_bars.csv",
               MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
               MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
               ROOT/"validation_verified_new_splits.json")
    gates = dict(reaches_60=bool(primary.net_return>=.60),
                 stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15),
                 validation_sha256={p.name:digest(p) for p in sources})
    data.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(gates,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(audit_log,indent=2),encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(gates,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
