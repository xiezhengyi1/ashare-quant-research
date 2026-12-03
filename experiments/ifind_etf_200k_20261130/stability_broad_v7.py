"""Freeze a causal, correlation-aware rotation rule on 2024–2025 ETF data."""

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
from .stability_broad_data import CATALOGUE, MIN_NOTIONAL, OUT, corporate
from .stability_v2_data import ROOT, SPAN


LOOKBACK = 63
PEER_CORR = .75
PORTFOLIO_CORR = .82


@dataclass(frozen=True)
class Rule:
    signal: str
    interval: int
    slots: int
    gross: float
    breadth_switch: bool

    @property
    def phases(self):
        return tuple(self.interval * i // 8 for i in range(4))

    def offsets(self, phase):
        return (phase,phase + self.interval//2)


def inputs(stage):
    panel = pd.read_csv(OUT/f"{stage}_bars.csv",header=[0,1],index_col=0,parse_dates=True)
    codes = json.loads((OUT/"train_codes.json").read_text(encoding="utf-8"))
    assert list(panel["close"]) == codes and panel.index.is_monotonic_increasing and panel.index.is_unique
    assert panel.index.to_series().between(*SPAN[stage]).all()
    for field in ("open","close","volume"):
        assert panel[field].stack().dropna().gt(0).all()
    assert panel["open"].notna().equals(panel["close"].notna())
    assert panel["open"].notna().equals(panel["volume"].notna())
    dates = panel.index.strftime("%Y-%m-%d")
    events, unmatched = corporate(stage, dates)
    assert not unmatched, unmatched
    return panel, events


def training_sha():
    file = Path(__file__).resolve()
    repo = file.parents[2]
    paths = [
        file, file.with_name("stability_broad_data.py"), file.with_name("stability_v2_data.py"),
        file.with_name("stability_v2.py"), file.with_name("stability.py"), file.with_name("goal_replay.py"),
        file.with_name("stability_notice_train.py"), file.with_name("stability_range_data.py"),
        file.with_name("stability_broad_cash.py"),
        file.with_name("backtest.py"), file.with_name("multifactor.py"), repo/"quantlab/core/fund_backtest.py",
        repo/"quantlab/core/fund_dividends.py", OUT/"train_codes.json", OUT/"train_bars.csv",
        OUT/"train_corporate_candidates.json", OUT/"train_new_splits.json", ROOT/"train_events_candidates.json",
        OUT/"train_official_dividends.json", OUT/"train_distribution_disclosures.csv",
        CATALOGUE/"candidate_quotes_2024_2025.csv", CATALOGUE/"first_listing_disclosures.csv",
        CATALOGUE/"termination_disclosures.csv",
    ]
    return {p.relative_to(repo).as_posix():digest(p) for p in paths}


def signals(bars, events):
    market_close = bars["close"]
    close = market_close.ffill()
    dividend = close*0
    split = close*0+1
    for event in events["dividends"]:
        dividend.loc[event["ex_date"],event["code"]] += event["per_share"]
    for event in events["splits"]:
        split.loc[event["date"],event["code"]] = event["ratio"]
    returns = np.log((close+dividend)*split/close.shift())
    short,medium,long = (returns.rolling(n).sum() for n in (10,21,LOOKBACK))
    notional = market_close*bars["volume"]
    liquid = notional.rolling(20,min_periods=18).median().ge(MIN_NOTIONAL)
    has_price = market_close.notna() & liquid & long.notna()
    trend = has_price & long.gt(0) & medium.gt(0)
    downside = np.sqrt(returns.clip(upper=0).pow(2).rolling(LOOKBACK).sum())
    activity = np.log(notional / notional.shift().rolling(21,min_periods=18).median())
    signed_activity = (np.sign(returns)*activity.clip(-1.5,1.5)).rolling(10,min_periods=8).mean()
    direction = .4*medium + .6*long
    rank = direction.where(has_price).rank(axis=1,pct=True)
    neighbor_strength = pd.DataFrame(index=rank.index,columns=rank.columns,dtype=float)
    breadth = pd.Series(index=rank.index,dtype=float)
    corr = np.full((len(returns),len(rank.columns),len(rank.columns)),np.nan,dtype=np.float32)
    rt = returns.to_numpy()
    market_available = has_price.to_numpy()
    momentum = direction.to_numpy()
    momentum_long = long.to_numpy()
    for i in range(LOOKBACK,len(returns)):
        window = rt[i-LOOKBACK+1:i+1]
        valid = np.isfinite(window).all(axis=0)
        idx = np.flatnonzero(valid)
        window = window[:,valid]
        centered = window-window.mean(axis=0)
        size = np.linalg.norm(centered,axis=0)
        idx = idx[size>0]
        unit = centered[:,size>0] / size[size>0]
        cross = unit.T @ unit
        np.fill_diagonal(cross,1.)
        corr[i][np.ix_(idx,idx)] = cross
        active = market_available[i,idx]
        code_idx = idx[active]
        linked = cross[np.ix_(active,active)] >= PEER_CORR
        peers = linked.sum(axis=1)
        peer_weights = 1/peers
        neighbor_strength.iloc[i,code_idx] = linked @ momentum[i,code_idx] / peers
        breadth.iloc[i] = peer_weights @ (momentum_long[i,code_idx] > 0) / peer_weights.sum()
    neighbor_rank = neighbor_strength.rank(axis=1,pct=True)
    resilience = (long / downside.where(downside.gt(0))).where(has_price).rank(axis=1,pct=True)
    acceleration = (medium-long/3).where(has_price).rank(axis=1,pct=True)
    persistence = (short - medium*10/21).where(has_price).rank(axis=1,pct=True)
    signals_ = {
        "momentum": rank,
        "peer_strength": .55*rank + .45*neighbor_rank,
        "acceleration": .45*resilience + .40*acceleration + .15*persistence,
        "activity_confirmation": .70*rank + .30*signed_activity.where(has_price).rank(axis=1,pct=True),
    }
    return {label:field.where(trend) for label,field in signals_.items()},breadth,corr


def allocations(scores,breadth,corr,dates,rule,phase):
    n = len(scores.columns)
    targets = np.full((len(dates),n),np.nan)
    sleeves = np.zeros((2,n),dtype=float)
    global_days = scores.index.get_indexer(dates)
    offsets = rule.offsets(phase)
    for i in sorted(set(range(offsets[0],len(dates),rule.interval)) | set(range(offsets[1],len(dates),rule.interval))):
        day = global_days[i]
        score = scores.iloc[day].to_numpy()
        ranked = np.argsort(-score,kind="stable")
        chosen = []
        for j in ranked[np.isfinite(score[ranked])]:
            if chosen and not (corr[day,j,chosen] < PORTFOLIO_CORR).all():
                continue
            chosen.append(j)
            if len(chosen) == rule.slots:
                break
        bucket = int(i % rule.interval == offsets[1])
        sleeves[bucket,:] = 0
        sleeves[bucket,chosen] = 1 / rule.slots
        gross = rule.gross * (.55 if rule.breadth_switch and breadth.iloc[day] < .48 else 1.)
        targets[i] = sleeves.mean(axis=0) * gross
    return pd.DataFrame(targets,index=dates,columns=scores.columns)


def replay(bars,events,weights,case):
    dates = weights.index
    first,last = dates[[0,-1]].strftime("%Y-%m-%d")
    if dates[0] > bars.index[0]:
        previous = bars.index[bars.index.get_loc(dates[0])-1]
        index = dates.insert(0,previous)
        weights = weights.reindex(index)
    index = weights.index
    # The extra session supplies opening references. Its target is null and the account has no positions.
    cash = [CashDistribution(**e) for e in events["dividends"] if first <= e["record_date"] <= last]
    split = [FundSplit(e["code"],e["date"],e["ratio"]) for e in events["splits"] if first <= e["date"] <= last]
    opened, closed, traded = (bars[field].loc[index] for field in ("open","close","volume"))
    assert closed.iloc[0].notna().all() or closed.ffill().iloc[1].notna().all()
    wide_limits = [code for code in weights if code.startswith("588") or code=="159915.SZ"]
    limits = pd.DataFrame(.1,index=index,columns=weights.columns)
    limits[wide_limits] = .20
    cost,lag = CASES[case]
    fitted = run_funds(opened,closed,traded,weights,limits,cash,
                       FundConfig(cost,initial_cash=CAPITAL,lag=lag,max_weight=1.,gross_limit=1.,
                                  half_drawdown=2.,exit_drawdown=2.),split)
    fitted["daily"] = fitted["daily"].loc[first:last]
    fitted["positions"] = fitted["positions"].loc[first:last]
    assert np.isfinite(fitted["daily"].nav).all()
    return fitted,cash,split


def inspect_prefix(bars, events, scores, breadth, corr, remove):
    last = str(bars.index[-remove-1].date())
    known = {"splits":[e for e in events["splits"] if e["date"]<=last],
             "dividends":[e for e in events["dividends"] if e["ex_date"]<=last]}
    short, breadth_short, corr_short = signals(bars.iloc[:-remove],known)
    for key in scores:
        pd.testing.assert_frame_equal(scores[key].iloc[:-remove],short[key])
    pd.testing.assert_series_equal(breadth.iloc[:-remove],breadth_short)
    np.testing.assert_array_equal(corr[:-remove],corr_short)


def train():
    bars,events = inputs("train")
    scores,breadth,corr = signals(bars,events)
    inspect_prefix(bars,events,scores,breadth,corr,35)
    records, summaries = [], []
    for fields in itertools.product(scores,(10,20),(2,3),(.75,.95),(False,True)):
        rule = Rule(*fields)
        assert len({rule.offsets(phase) for phase in rule.phases}) == 4
        local = []
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                weights = allocations(scores[rule.signal],breadth,corr,dates,rule,phase)
                for case in CASES:
                    fitted,_,_ = replay(bars,events,weights,case)
                    local.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(fitted)))
        records.extend(local)
        table = pd.DataFrame(local)
        worst_net = table.net_return.min()
        worst_dd = table.max_drawdown.min()
        summaries.append(dict(**asdict(rule),worst_return=worst_net,worst_drawdown=worst_dd,
                              q25_return=table.net_return.quantile(.25),median_return=table.net_return.median(),
                              training_gate=worst_net>=-.05 and worst_dd>=-.15 and table.net_return.median()>.05))
    rank = pd.DataFrame(summaries).sort_values(["training_gate","q25_return","worst_drawdown","median_return"],
                                               ascending=False,kind="stable")
    pd.DataFrame(records).to_csv(OUT/"training_runs.csv",index=False)
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    print(rank.head(10).to_string(index=False),flush=True)
    choice = rank.iloc[0]
    if choice.training_gate:
        selected = Rule(**{k: choice[k].item() if isinstance(choice[k],np.generic) else choice[k]
                           for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(locked_at=datetime.now(timezone.utc).isoformat(),training_end=TRAIN_END,
                           rule=asdict(selected),cases=list(CASES), phases=selected.phases,
                           codes=list(bars["close"]),sha256=training_sha()),stream,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==training_sha()
    assert tuple(lock["phases"])==Rule(**lock["rule"]).phases and lock["cases"]==list(CASES)
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old, old_events = inputs("train")
    new, new_events = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1])
    bars = pd.concat([old,new])
    events = {name:old_events[name]+new_events[name] for name in old_events}
    scores,breadth,corr = signals(bars,events)
    inspect_prefix(bars,events,scores,breadth,corr,15)
    scores = scores[rule.signal]
    records, checks = [], {}
    for phase in rule.phases:
        weights = allocations(scores,breadth,corr,new.index,rule,phase)
        pd.testing.assert_frame_equal(weights.iloc[:-15],allocations(scores.iloc[:-15],breadth.iloc[:-15],
                                                                     corr[:-15],new.index[:-15],rule,phase))
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,cash,split = replay(bars,events,weights,case)
            records.append(dict(phase=phase,case=case,**stats(fitted)))
            checks[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],cash,split,CASES[case][0])
            for ledger in ("daily","trades","positions","dividends"):
                fitted[ledger].to_csv(OUT/f"phase{phase}_{case}_{ledger}.csv")
    data = pd.DataFrame(records)
    data.to_csv(OUT/"validation_2026.csv",index=False)
    main = data.loc[data.phase.eq(0)&data.case.eq("base")].iloc[0]
    results = dict(reaches_60=bool(main.net_return>=.60),
                   stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15),
                   validation_inputs={p.name:digest(p) for p in (OUT/"validation_bars.csv",
                                      OUT/"validation_corporate_candidates.json",OUT/"validation_new_splits.json",
                                      OUT/"validation_official_dividends.json",
                                      ROOT/"validation_events_candidates.json",ROOT/"validation_verified_new_splits.json")})
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[cli.parse_args().stage]()
