"""Select a delayed net-asset-value rotation using 2024–2025 data only."""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_nav_history_data import OUT as NAV_ARCHIVE
from .stability_nav_history_data import fetch
from .stability_new_listings_v12 import OUT as BARS
from .stability_new_listings_v12 import Rule, inputs, model, replay, schedule, sources
from .stability_v2_data import ROOT


OUT = NAV_ARCHIVE.parent/"published_nav_v15"
LAGS = (4,6)
FAMILIES = ("price_control","nav_agreement","nav_and_basis")


def archive_hashes():
    code = Path(__file__).resolve()
    files = (code,code.with_name("stability_nav_history_data.py"),NAV_ARCHIVE/"training_unit_nav.csv",
             NAV_ARCHIVE/"training_nav_coverage.csv",NAV_ARCHIVE/"train_publication_label_probe.json")
    return {**sources(),**{f.relative_to(code.parents[2]).as_posix():digest(f) for f in files}}


def nav_inputs(stage,bars):
    csv = NAV_ARCHIVE/"training_unit_nav.csv" if stage=="train" else OUT/"validation_unit_nav.csv"
    data = pd.read_csv(csv,parse_dates=["date"])
    assert data.date.le(pd.Timestamp(TRAIN_END if stage=="train" else VALIDATION[1])).all()
    nav = data.pivot(index="date",columns="code",values="unit_nav").reindex_like(bars["close"])
    assert nav.stack().dropna().gt(0).all()
    return nav


def collect_validation():
    lock = read_lock()
    folder = OUT/"raw_validation"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        work = [pool.submit(fetch,code,*VALIDATION,folder) for code in lock["codes"]]
        data = pd.concat([t.result() for t in work],ignore_index=True)
    assert data.date.between(*VALIDATION).all() and not data.duplicated(["code","date"]).any()
    data.sort_values(["date","code"]).to_csv(OUT/"validation_unit_nav.csv",index=False)
    print(f"{len(data)} valuation rows in the isolated validation archive",flush=True)


def linked_valuation(bars,events,nav):
    own = nav.ffill()
    cash,split = own*0,own*0+1
    for event in events["dividends"]:
        cash.at[event["ex_date"],event["code"]] += event["per_share"]
    for event in events["splits"]:
        record = nav.index[nav.index.get_loc(event["date"])-1]
        assert cash.at[record,event["code"]]==0.
        split.at[record,event["code"]] = event["ratio"]
    nav_return = np.log((own+cash)*split/own.shift())
    matched = np.log(bars["close"]/split/nav)
    return nav_return,matched,split


def predictors(bars,events,nav):
    scores,corr,sigma = model(bars,events)
    r,raw,_ = linked_valuation(bars,events,nav)
    med,long = (r.rolling(n).sum().where(nav.notna()) for n in (21,63))
    relative_basis = raw-raw.shift().rolling(63,min_periods=45).median()
    measures = {}
    for lag in LAGS:
        delayed_med,delayed_long = med.shift(lag),long.shift(lag)
        basis = relative_basis.shift(lag)
        present = delayed_med.notna()&delayed_long.notna()&basis.notna()&scores["momentum"].notna()
        price_rank = scores["momentum"].where(present).rank(axis=1,pct=True)
        quality = (.4*delayed_med+.6*delayed_long).where(present).rank(axis=1,pct=True)
        value = (-basis).where(present).rank(axis=1,pct=True)
        agrees = delayed_med.gt(0)&delayed_long.gt(0)
        measures[lag] = {
            "price_control":price_rank,
            "nav_agreement":(.4*price_rank+.6*quality).where(agrees),
            "nav_and_basis":(.45*price_rank+.40*quality+.15*value).where(agrees),
        }
    return measures,corr,sigma


def probe_prefix(bars,events,nav,full,removed):
    last = str(bars.index[-removed-1].date())
    trimmed = {"splits":[e for e in events["splits"] if e["date"]<=last],
               "dividends":[e for e in events["dividends"] if e["ex_date"]<=last]}
    short = predictors(bars.iloc[:-removed],trimmed,nav.iloc[:-removed])
    for lag in LAGS:
        for tag in FAMILIES:
            pd.testing.assert_frame_equal(full[0][lag][tag].iloc[:-removed],short[0][lag][tag])
    np.testing.assert_array_equal(full[1][:-removed],short[1])
    pd.testing.assert_frame_equal(full[2].iloc[:-removed],short[2])
    return short


def train():
    OUT.mkdir(exist_ok=True)
    bars,events,_ = inputs("train")
    nav = nav_inputs("train",bars)
    normalized,basis,split = linked_valuation(bars,events,nav)
    rows_ = []
    for event in events["splits"]:
        code,day = event["code"],event["date"]
        record = nav.index[nav.index.get_loc(day)-1]
        rows_.append(dict(code=code,trading_date=day,valuation_conversion_date=record,ratio=split.at[record,code],
                          corrected_nav_return=np.expm1(normalized.at[record,code]),
                          corrected_basis=np.expm1(basis.at[record,code])))
    pd.DataFrame(rows_).to_csv(OUT/"train_nav_split_checks.csv",index=False)
    features,corr,sigma = predictors(bars,events,nav)
    probe_prefix(bars,events,nav,(features,corr,sigma),35)
    rows = []
    for spec in itertools.product(FAMILIES,(10,20),(1,2),(.22,.50)):
        rule = Rule(*spec)
        for lag, (fold,span) in itertools.product(LAGS,FOLDS.items()):
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                targets = schedule(features[lag][rule.signal],corr,sigma,dates,rule,phase)
                for case in CASES:
                    ledger,*_ = replay(bars,events,targets,case)
                    rows.append(dict(**asdict(rule),nav_lag=lag,fold=fold,phase=phase,case=case,**stats(ledger)))
    data = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    match = [*fields[1:],"nav_lag","fold","phase","case"]
    controls = data.loc[data.signal.eq("price_control"),[*match,"net_return","max_drawdown"]]
    paired = data.merge(controls,on=match,validate="many_to_one",suffixes=("","_price"))
    paired["edge"] = paired.net_return-paired.net_return_price
    paired["quality_edge"] = paired.edge+paired.max_drawdown-paired.max_drawdown_price
    grouped = paired.groupby(fields,sort=False).agg(
        min_net=("net_return","min"),dd=("max_drawdown","min"),
        median_net=("net_return","median"),q25=("net_return",lambda s:s.quantile(.25)),
        net_edge=("edge","median"),quality_edge=("quality_edge","median"))
    folds = paired.groupby([*fields,"fold"]).quality_edge.median()
    grouped["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    grouped["training_gate"] = (grouped.min_net.ge(-.05)&grouped.dd.ge(-.15)&grouped.median_net.ge(.05)&
                                grouped.positive_folds.ge(2)&grouped.quality_edge.gt(0))
    rank = grouped.reset_index().sort_values(["training_gate","q25","dd"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    paired.to_csv(OUT/"training_runs.csv",index=False)
    folds.to_csv(OUT/"training_pair_by_fold.csv")
    print(rank.head(10).to_string(index=False),flush=True)
    best = rank.iloc[0]
    if best.training_gate:
        rule = Rule(**{k:best[k].item() if isinstance(best[k],np.generic) else best[k] for k in fields})
        with (OUT/"lock.json").open("x",encoding="utf-8") as f:
            json.dump(dict(rule=asdict(rule),training_end=TRAIN_END,lags=LAGS,phases=rule.phases,
                           cases=list(CASES),codes=list(nav),sha256=archive_hashes(),
                           locked_at=datetime.now(timezone.utc).isoformat()),f,indent=2)


def read_lock():
    state = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert state["training_end"]==TRAIN_END and state["sha256"]==archive_hashes()
    assert tuple(state["lags"])==LAGS and tuple(state["phases"])==Rule(**state["rule"]).phases
    assert state["cases"]==list(CASES)
    return state


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old,old_events,_ = inputs("train")
    new,new_events,_ = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and list(new["close"])==lock["codes"]
    bars = pd.concat([old,new])
    events = {key:old_events[key]+new_events[key] for key in old_events}
    nav = pd.concat([nav_inputs("train",old),nav_inputs("validation",new)])
    full = predictors(bars,events,nav)
    short = probe_prefix(bars,events,nav,full,23)
    checks,rows = {},[]
    for lag,phase in itertools.product(LAGS,rule.phases):
        weights = schedule(full[0][lag][rule.signal],full[1],full[2],new.index,rule,phase)
        earlier = schedule(short[0][lag][rule.signal],short[1],short[2],new.index[:-23],rule,phase)
        pd.testing.assert_frame_equal(weights.iloc[:-23],earlier)
        weights.to_csv(OUT/f"lag{lag}_phase{phase}_targets.csv")
        for case in CASES:
            fitted,opens,marks,rights,splits = replay(bars,events,weights,case)
            rows.append(dict(nav_lag=lag,phase=phase,case=case,**stats(fitted)))
            checks[f"{lag}:{phase}:{case}"] = audit(fitted,opens,marks,rights,splits,CASES[case][0])
            for ledger in ("daily","trades","positions","dividends"):
                fitted[ledger].to_csv(OUT/f"lag{lag}_phase{phase}_{case}_{ledger}.csv")
    data = pd.DataFrame(rows)
    central = data.loc[data.nav_lag.eq(LAGS[0])&data.phase.eq(0)&data.case.eq("base")].iloc[0]
    input_hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in (
        OUT/"validation_unit_nav.csv",BARS/"validation_bars.csv",BARS/"validation_extra_events.json")}
    status = dict(reaches_60=bool(central.net_return>=.60),validation_sha256=input_hashes,
                  stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15))
    data.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    commands = {"train":train,"collect_validation":collect_validation,"validate":validate}
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=tuple(commands))
    commands[cli.parse_args().stage]()
