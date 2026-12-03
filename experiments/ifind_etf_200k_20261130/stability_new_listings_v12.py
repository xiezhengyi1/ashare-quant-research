"""Train one chronology-aware rotation on the expanded ETF archive."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .backtest import CAPITAL
from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_v7 import LOOKBACK, OUT as MARKET, inputs as old_inputs, signals, training_sha
from .stability_new_listings_actions import HISTORY
from .stability_new_listings_data import OUT
from .stability_v2_data import ROOT, SPAN
from .stability_v3 import indicators


@dataclass(frozen=True)
class Rule:
    signal: str
    period: int
    slots: int
    risk_budget: float

    @property
    def phases(self):
        return tuple(self.period*i//8 for i in range(4))


def sources():
    file = Path(__file__).resolve()
    root = file.parents[2]
    fixed = [
        file, file.with_name("stability_v3.py"), file.with_name("stability_new_listings_data.py"),
        file.with_name("stability_new_listings_actions.py"),file.with_name("stability_broad_validation_actions.py"),
        OUT/"train_new_quotes.csv",OUT/"train_listing_coverage.csv",OUT/"train_eligibility.csv",
        OUT/"train_new_codes.json",OUT/"train_extra_events.json",OUT/"train_cash_reconciliation.csv",OUT/"train_bars.csv",
    ]
    return {**training_sha(),**{p.relative_to(root).as_posix():digest(p) for p in fixed}}


def inputs(stage):
    old,events = old_inputs(stage)
    bars = pd.read_csv(OUT/f"{stage}_bars.csv",header=[0,1],index_col=0,parse_dates=True)
    extra = json.loads((OUT/f"{stage}_extra_events.json").read_text(encoding="utf-8"))
    new = json.loads((OUT/"train_new_codes.json").read_text(encoding="utf-8"))
    assert set(bars["close"])==set(old["close"])|set(new) and bars.index.equals(old.index)
    assert bars.index.to_series().between(*SPAN[stage]).all()
    assert bars["close"].notna().equals(bars["open"].notna()) and bars["close"].notna().equals(bars["volume"].notna())
    assert bars["close"].loc[:,new].iloc[-1].notna().all()
    return bars,{k:events[k]+extra[k] for k in events},new


def model(bars,events):
    scores,_,corr = signals(bars,events)
    _,_,r,_ = indicators(bars,events)
    history = bars["close"].notna().cumsum().ge(HISTORY)
    measured = scores["momentum"].notna()&history
    total = r.fillna(0).cumsum()
    efficient = r.rolling(63).sum()/r.abs().rolling(63).sum()
    peak_proximity = total - total.rolling(42).max()
    persistent = (.50*scores["momentum"]+.30*efficient.where(measured).rank(axis=1,pct=True)
                  +.20*peak_proximity.where(measured).rank(axis=1,pct=True))
    sigma = r.rolling(LOOKBACK).std()*np.sqrt(244)
    return {"momentum":scores["momentum"].where(measured),
            "acceleration":scores["acceleration"].where(measured),
            "persistent_extension":persistent.where(measured)},corr,sigma


def prefix(bars,events,features,corr,sigma,removed):
    allowed = str(bars.index[-removed-1].date())
    known = {"splits":[e for e in events["splits"] if e["date"]<=allowed],
             "dividends":[e for e in events["dividends"] if e["ex_date"]<=allowed]}
    trimmed = model(bars.iloc[:-removed],known)
    for k,score in features.items():
        pd.testing.assert_frame_equal(score.iloc[:-removed],trimmed[0][k])
    np.testing.assert_array_equal(corr[:-removed],trimmed[1])
    pd.testing.assert_frame_equal(sigma.iloc[:-removed],trimmed[2])
    return trimmed


def schedule(scores,corr,sigma,dates,rule,phase):
    offsets = (phase,phase+rule.period//2)
    picks = [[],[]]
    output = np.full((len(dates),len(scores.columns)),np.nan)
    scheduled = sorted(j for offset in offsets for j in range(offset,len(dates),rule.period))
    for i in scheduled:
        at = scores.index.get_loc(dates[i])
        slot = int(i%rule.period==offsets[1])
        other = picks[1-slot]
        pool = scores.iloc[at].dropna().sort_values(ascending=False,kind="stable")
        chosen = []
        for j in scores.columns.get_indexer(pool.index):
            if j in other or (other+chosen and not (corr[at,j,other+chosen]<.82).all()):
                continue
            chosen.append(j)
            if len(chosen)==rule.slots:
                break
        picks[slot] = chosen
        active = other+chosen
        output[i] = 0.
        if active:
            vol = sigma.iloc[at,active].to_numpy()
            covariance = .8*corr[at][np.ix_(active,active)]+.2*np.eye(len(active))
            expected = np.sqrt(vol @ covariance @ vol)/len(active)
            assert np.isfinite(expected) and expected>0
            target = min(.95*len(active)/(2*rule.slots),rule.risk_budget/expected)
            output[i,active] = target/len(active)
    return pd.DataFrame(output,index=dates,columns=scores.columns)


def replay(bars,events,weights,case):
    dates = weights.index
    first,last = dates[[0,-1]].strftime("%Y-%m-%d")
    start = bars.index.get_loc(dates[0])
    index = dates.insert(0,bars.index[start-1])
    traded_codes = weights.columns[weights.gt(0).any()]
    weights = weights.loc[:,traded_codes].reindex(index)
    market = bars["close"][traded_codes]
    listed = market.notna().cummax().loc[index]
    close = market.loc[index].where(listed,0.)
    close.iloc[0] = market.iloc[:start].ffill().iloc[-1].fillna(0)
    open_ = bars["open"].loc[index,traded_codes]
    volume = bars["volume"].loc[index,traded_codes]
    assert not weights.gt(0).where(~listed,False).any().any()
    limits = pd.DataFrame(.10,index=index,columns=traded_codes)
    wide = [c for c in traded_codes if c.startswith(("588","589")) or c=="159915.SZ"]
    limits[wide] = .20
    cash = [CashDistribution(**e) for e in events["dividends"]
            if e["code"] in traded_codes and first<=e["record_date"]<=last]
    splits = [FundSplit(e["code"],e["date"],e["ratio"]) for e in events["splits"]
              if e["code"] in traded_codes and first<=e["date"]<=last]
    cost,lag = CASES[case]
    recorded = run_funds(open_,close,volume,weights,limits,cash,
                         FundConfig(cost,initial_cash=CAPITAL,lag=lag,max_weight=1.,gross_limit=1.,
                                    half_drawdown=2.,exit_drawdown=2.),splits)
    for key in ("daily","positions"):
        recorded[key] = recorded[key].loc[first:last]
    assert recorded["positions"].where(~listed.loc[dates],0).eq(0).all().all()
    assert np.isfinite(recorded["daily"].nav).all()
    split_multiplier = pd.DataFrame(1,index=index,columns=traded_codes)
    for e in splits:
        split_multiplier.at[pd.Timestamp(e.effective_date),e.code] = e.ratio
    cumulative = split_multiplier.cumprod()
    marks = (close*cumulative).ffill()/cumulative
    return recorded,open_.loc[dates],marks.loc[dates],cash,splits


def train():
    broad,events,new = inputs("train")
    universe_runs = []
    for label,bars in (("expanded",broad),("original",broad.loc[:,~broad.columns.get_level_values(1).isin(new)])):
        local_events = {k:[e for e in items if e["code"] in bars["close"]] for k,items in events.items()}
        features,corr,sigma = model(bars,local_events)
        prefix(bars,local_events,features,corr,sigma,31)
        for setup in itertools.product(features,(10,20),(1,2),(.22,.50)):
            rule = Rule(*setup)
            for fold,span in FOLDS.items():
                dates = bars.loc[slice(*span)].index
                for phase in rule.phases:
                    orders = schedule(features[rule.signal],corr,sigma,dates,rule,phase)
                    for case in CASES:
                        ledger,*_ = replay(bars,local_events,orders,case)
                        universe_runs.append(dict(universe=label,**asdict(rule),fold=fold,phase=phase,case=case,
                                                  **stats(ledger)))
    runs = pd.DataFrame(universe_runs)
    paired = runs.loc[runs.universe.eq("expanded")].merge(runs.loc[runs.universe.eq("original")],
             on=[*Rule.__annotations__,"fold","phase","case"],validate="one_to_one",suffixes=("","_original"))
    paired["net_delta"] = paired.net_return-paired.net_return_original
    paired["risk_delta"] = paired.net_delta+paired.max_drawdown-paired.max_drawdown_original
    rank = paired.groupby(list(Rule.__annotations__)).agg(
        worst_return=("net_return","min"),worst_drawdown=("max_drawdown","min"),
        q25_return=("net_return",lambda x:x.quantile(.25)),median_return=("net_return","median"),
        median_expansion_delta=("net_delta","median"),median_risk_delta=("risk_delta","median"))
    rank["training_gate"] = rank.worst_return.ge(-.05)&rank.worst_drawdown.ge(-.15)&rank.median_return.ge(.05)
    rank = rank.reset_index().sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    runs.to_csv(OUT/"training_runs.csv",index=False)
    paired.to_csv(OUT/"training_pairs.csv",index=False)
    print(rank.head(10).to_string(index=False),flush=True)
    best = rank.iloc[0]
    if best.training_gate:
        rule = Rule(**{k:best[k].item() if isinstance(best[k],np.generic) else best[k] for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as file:
            json.dump(dict(rule=asdict(rule),training_end=TRAIN_END,new_codes=new,sha256=sources(),
                           locked_at=datetime.now(timezone.utc).isoformat(),phases=rule.phases,
                           cases=list(CASES)),file,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==sources()
    assert lock["cases"]==list(CASES) and tuple(lock["phases"])==Rule(**lock["rule"]).phases
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old,old_events,_ = inputs("train")
    new,new_events,codes = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and lock["new_codes"]==codes
    bars = pd.concat([old,new])
    events = {k:old_events[k]+new_events[k] for k in old_events}
    scores,corr,sigma = model(bars,events)
    shorter = prefix(bars,events,scores,corr,sigma,21)
    rows,reconciled = [],{}
    for phase in rule.phases:
        allocation = schedule(scores[rule.signal],corr,sigma,new.index,rule,phase)
        pd.testing.assert_frame_equal(allocation.iloc[:-21],
             schedule(shorter[0][rule.signal],shorter[1],shorter[2],new.index[:-21],rule,phase))
        allocation.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,opened,marks,cash,split = replay(bars,events,allocation,case)
            rows.append(dict(phase=phase,case=case,**stats(fitted)))
            reconciled[f"{phase}:{case}"] = audit(fitted,opened,marks,cash,split,CASES[case][0])
            for state in ("daily","trades","positions","dividends"):
                fitted[state].to_csv(OUT/f"phase{phase}_{case}_{state}.csv")
    out = pd.DataFrame(rows)
    central = out.loc[out.phase.eq(0)&out.case.eq("base")].iloc[0]
    checks = (OUT/"validation_bars.csv",OUT/"validation_extra_events.json",MARKET/"validation_bars.csv",
              MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
              MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
              ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(central.net_return>=.60),
                stable=bool(out.net_return.min()>=0 and out.max_drawdown.min()>=-.15),
                validation_sha256={str(file.relative_to(ROOT)):digest(file) for file in checks})
    out.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(reconciled,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(out.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[cli.parse_args().stage]()
