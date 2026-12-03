"""Frozen, chronologically fitted factor ranking with staggered ETF allocations."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest, simulate
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS, ROOT as DATA


OUT = DATA / "rank_v3"
HORIZON = 20
PHASES = (0, 1, 2, 3)
INTERVAL = 20
GROUPS = pd.Series(ASSETS, name="group")
RANK_FOLDS = {"2024Q4":("2024-10-08","2024-12-31"),
              **{key:FOLDS[key] for key in ("2025H1","2025H2")}}


@dataclass(frozen=True)
class Policy:
    signal: str
    tranches: int
    slots: int
    gross: float
    risk_target: float


def signature():
    path = Path(__file__).resolve()
    repo = path.parents[2]
    items = [path, path.with_name("stability.py"), path.with_name("stability_v2.py"),
             path.with_name("stability_v2_data.py"), path.with_name("backtest.py"),
             path.with_name("multifactor.py"), path.with_name("goal_replay.py"),
             repo/"quantlab/core/fund_backtest.py", repo/"quantlab/core/fund_dividends.py",
             DATA/"train_bars.csv", DATA/"train_events_candidates.json"]
    return {item.name:digest(item) for item in items}


def indicators(bars, events):
    mark = bars["close"].ffill()
    payout, ratio = mark*0, mark*0+1
    for e in events["dividends"]:
        payout.loc[e["ex_date"],e["code"]] += e["per_share"]
    for s in events["splits"]:
        ratio.loc[s["date"],s["code"]] = s["ratio"]
    ret = np.log((mark+payout)*ratio/mark.shift())
    total = np.exp(ret.fillna(0).cumsum()).where(mark.notna())
    adjusted_open = (bars["open"]+payout)*ratio/mark.shift()*total.shift()
    volume = bars["volume"]/ratio.cumprod()
    volume_signal = np.log(volume/volume.shift().rolling(21,min_periods=19).median()).clip(-1.5,1.5)
    cash_flow = (np.sign(ret)*volume_signal).rolling(21,min_periods=19).mean()
    movers = ret.T.groupby(GROUPS.reindex(ret.columns)).mean().T
    residual = ret.sub(movers.median(axis=1),axis=0)
    neg = np.sqrt(ret.clip(upper=0).pow(2).rolling(63).mean())
    momentum = {n:ret.rolling(n).sum() for n in (10,21,63,84,126)}
    raw = {
        "return_21": momentum[21], "return_63":momentum[63], "return_126":momentum[126],
        "distance_to_high_84": total/total.rolling(84).max()-1,
        "direction_efficiency_63":momentum[63]/ret.abs().rolling(63).sum(),
        "downside_adjusted_63":momentum[63]/neg.where(neg.gt(0)),
        "residual_momentum_63":residual.rolling(63).sum()/residual.rolling(63).std(),
        "volume_confirmation_21":cash_flow,
        "short_pullback":-momentum[10],
    }
    features = {name:value.replace([np.inf,-np.inf],np.nan).rank(axis=1,pct=True)-.5
                for name,value in raw.items()}
    liquid = (bars["close"]*bars["volume"]).rolling(20,min_periods=18).median().ge(5_000_000)
    eligible = liquid & bars["close"].notna() & (total > total.rolling(84).mean()) & momentum[63].gt(0)
    return features,eligible,ret,adjusted_open


def labels(adjusted_open):
    future = adjusted_open.shift(-HORIZON-1)/adjusted_open.shift(-1)-1
    target = future.rank(axis=1,pct=True)-.5
    end = pd.Series(adjusted_open.index,index=adjusted_open.index).shift(-HORIZON-1)
    return target,end


def fit(features, label, end, cutoff):
    dates = end.index[end.lt(pd.Timestamp(cutoff))]
    data = pd.concat({name:field.loc[dates].stack() for name,field in features.items()},axis=1)
    data["label"] = label.loc[dates].stack()
    data = data.dropna()
    assert len(data) > 100 and end.loc[data.index.get_level_values(0)].max() < pd.Timestamp(cutoff)
    groups = data.index.get_level_values(1).map(ASSETS)
    weights = pd.Series(1.,index=data.index).groupby([data.index.get_level_values(0),groups]).transform("count").rdiv(1)
    x = data[list(features)].to_numpy()
    y = data.label.to_numpy()
    w = weights.to_numpy()
    xm = np.average(x,axis=0,weights=w)
    ym = np.average(y,weights=w)
    x = x - xm
    y = y - ym
    covariance = (x.T*w) @ x / w.sum()
    # Penalize concentration in any factor relative to the average factor variance.
    penalty = np.eye(x.shape[1]) * (np.trace(covariance)/x.shape[1])
    coef = np.linalg.solve(covariance+penalty,(x.T*w) @ y / w.sum())
    return dict(cutoff=str(pd.Timestamp(cutoff).date()),
                last_label=str(end.loc[data.index.get_level_values(0)].max().date()),
                observations=len(data), intercept=float(ym-xm@coef), coefficients=dict(zip(features,coef.tolist())))


def scores(features, eligible, model):
    fits = sum(features[k]*v for k,v in model["coefficients"].items())+model["intercept"]
    trend = .2*features["return_21"]+.35*features["return_63"]+.45*features["return_126"]
    breakout = .5*trend+.25*features["direction_efficiency_63"]+.25*features["distance_to_high_84"]
    hybrid = .5*fits.rank(axis=1,pct=True)+.5*breakout.rank(axis=1,pct=True)
    return {k:v.where(eligible) for k,v in dict(ridge=fits,hybrid=hybrid,breakout=breakout).items()}


def stagger(score, dates, params, phase, covariance):
    parts = []
    for delay in range(params.tranches):
        offset = phase+delay*INTERVAL//params.tranches
        target = pd.DataFrame(np.nan,index=dates,columns=score.columns)
        for day in dates[offset::INTERVAL]:
            # A stably sorted score keeps ties independent of future data.
            rank = score.loc[day].dropna().sort_values(ascending=False,kind="stable")
            chosen = rank.loc[~rank.index.map(ASSETS).duplicated()].head(params.slots).index
            target.loc[day] = 0.
            target.loc[day,chosen] = params.gross/params.slots
        parts.append(target)
    proposal = sum(p.ffill().fillna(0) for p in parts)/params.tranches
    scheduled = pd.concat([p.notna().any(axis=1) for p in parts],axis=1).any(axis=1)
    result = proposal.where(scheduled,axis=0)
    for day in dates[scheduled]:
        weight = result.loc[day]
        names = weight.index[weight.gt(0)]
        if len(names):
            common = covariance[day].loc[names,names].to_numpy()
            w = weight.loc[names].to_numpy()
            forecast = np.sqrt(max(0.,252*(w@common@w)))
            if forecast > params.risk_target:
                result.loc[day] *= params.risk_target/forecast
    return result


def risk_matrices(returns, dates):
    return {day:returns.loc[:day].tail(63).fillna(0).cov() for day in dates}


def train():
    OUT.mkdir(exist_ok=True)
    bars, events = load("train",TRAIN_SPLITS)
    fields,eligible,ret,o = indicators(bars,events)
    outcome,end = labels(o)
    models = {fold:fit(fields,outcome,end,bounds[0]) for fold,bounds in RANK_FOLDS.items()}
    covariances,signals,periods = {},{},{}
    for fold,bounds in RANK_FOLDS.items():
        dates = bars.loc[slice(*bounds)].index
        periods[fold] = dates
        covariances[fold] = risk_matrices(ret,dates)
        signals[fold] = scores(fields,eligible,models[fold])
    hypotheses = [Policy(*values) for values in itertools.product(
        ("ridge","hybrid","breakout"),(2,4),(3,4),(.85,.98),(.18,.25))]
    ranking,days = [],[]
    for params in hypotheses:
        rows = []
        for fold,dates in periods.items():
            for phase in PHASES:
                target = stagger(signals[fold][params.signal],dates,params,phase,covariances[fold])
                for case in CASES:
                    fitted,_,_ = simulate(bars,events,target,case)
                    rows.append(dict(**asdict(params),fold=fold,phase=phase,case=case,**stats(fitted)))
        days.extend(rows)
        group = pd.DataFrame(rows)
        worst = float(group.net_return.min())
        dd = float(group.max_drawdown.min())
        ranking.append(dict(**asdict(params),worst_return=worst,worst_dd=dd,
                            lower_quartile=float(group.net_return.quantile(.25)),
                            median_return=float(group.net_return.median()),
                            qualified=worst>=-.05 and dd>=-.15))
    ranking = pd.DataFrame(ranking).sort_values(
        ["qualified","lower_quartile","worst_return","worst_dd"],ascending=False,kind="stable")
    ranking.to_csv(OUT/"ranking_2024_2025.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/"training_runs.csv",index=False)
    print(ranking.head(10).to_string(index=False))
    eligible_rules = ranking[ranking.qualified]
    if eligible_rules.empty:
        return
    winner = eligible_rules.iloc[0]
    params = Policy(**{key:winner[key].item() if isinstance(winner[key],np.generic) else winner[key]
                       for key in Policy.__annotations__})
    locked = dict(created_at=datetime.now(timezone.utc).isoformat(),training_end=TRAIN_END,
                  validation_span=VALIDATION,active_policy=asdict(params),primary_phase=0,
                  target_net=.60,max_drawdown=.15,source_sha256=signature(),
                  rolling_fits=models,final_fit=fit(fields,outcome,end,"2026-01-01"))
    with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
        json.dump(locked,stream,indent=2)
    print(json.dumps({key:locked[key] for key in ("active_policy","final_fit")},indent=2))


def validate():
    locked = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert locked["source_sha256"]==signature()
    assert locked["training_end"]==TRAIN_END and locked["final_fit"]["last_label"]<=TRAIN_END
    params = Policy(**locked["active_policy"])
    pre,pre_events = load("train",TRAIN_SPLITS)
    new_splits = json.loads((DATA/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
    new,new_events = load("validation",new_splits)
    whole = pd.concat([pre,new])
    events = {key:pre_events[key]+new_events[key] for key in pre_events}
    fields,eligible,ret,_ = indicators(whole,events)
    prediction = scores(fields,eligible,locked["final_fit"])[params.signal]
    cutoff = whole.index[-11].strftime("%Y-%m-%d")
    prefix_events = {key:[evt for evt in events[key] if evt[field] <= cutoff]
                     for key,field in (("dividends","ex_date"),("splits","date"))}
    pref_fields,pref_eligible,pref_ret,_ = indicators(whole.iloc[:-10],prefix_events)
    pref_prediction = scores(pref_fields,pref_eligible,locked["final_fit"])[params.signal]
    pd.testing.assert_frame_equal(prediction.iloc[:-10],pref_prediction)
    covariances = risk_matrices(ret,new.index)
    prior_covariances = risk_matrices(pref_ret,new.index[:-10])
    report,checks = [],{}
    for phase in PHASES:
        target = stagger(prediction,new.index,params,phase,covariances)
        pd.testing.assert_frame_equal(target.iloc[:-10],
            stagger(pref_prediction,new.index[:-10],params,phase,prior_covariances))
        for case in CASES:
            fitted,payouts,splits = simulate(new,new_events,target,case)
            checks[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],payouts,splits,CASES[case][0])
            report.append(dict(phase=phase,case=case,**stats(fitted)))
            if case=="base":
                for kind in ("positions","daily","trades"):
                    fitted[kind].to_csv(OUT/f"phase{phase}_{kind}.csv")
                target.to_csv(OUT/f"phase{phase}_targets.csv")
    report = pd.DataFrame(report)
    base = report[report.case.eq("base")]
    primary = base.loc[base.phase.eq(locked["primary_phase"])].iloc[0]
    gate = dict(net=float(primary.net_return),reaches_60=bool(primary.net_return>=locked["target_net"]),
                maximum_drawdown=float(report.max_drawdown.min()),
                stable=bool(report.max_drawdown.min()>=-locked["max_drawdown"] and base.net_return.ge(0).all()))
    report.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"validation_audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(report.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
