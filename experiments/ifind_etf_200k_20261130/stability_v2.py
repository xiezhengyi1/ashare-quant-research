"""Train broader ETF factors, freeze one rule, and validate it without re-selection."""

import argparse
import json
import itertools
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BASE, CAPITAL, STRESS
from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest, simulate
from .stability_v2_data import ASSETS, ROOT


TRAIN_SPLITS = [
    dict(code="512800.SH", date="2025-07-07", ratio=2,
         source="https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-07-07/512800_20250707_PJ9L.pdf")
]


@dataclass(frozen=True)
class Parameters:
    factor: str
    slots: int
    gross: float
    interval: int
    breadth_switch: bool

    @property
    def phases(self):
        return [self.interval * i // 4 for i in range(4)]


def hashes():
    this = Path(__file__).resolve()
    root = this.parents[2]
    sources = [this, this.with_name("stability.py"), this.with_name("stability_v2_data.py"),
               this.with_name("backtest.py"), this.with_name("multifactor.py"),
               root/"quantlab/core/fund_backtest.py", root/"quantlab/core/fund_dividends.py",
               ROOT/"train_bars.csv", ROOT/"train_events_candidates.json"]
    return {item.name: digest(item) for item in sources}


def load(split, extra_splits):
    bars = pd.read_csv(ROOT / f"{split}_bars.csv", index_col=0, header=[0,1], parse_dates=True)
    data = json.loads((ROOT/f"{split}_events_candidates.json").read_text(encoding="utf-8"))
    start, end = ("2024-01-01", TRAIN_END) if split == "train" else VALIDATION
    assert bars.index.is_unique and bars.index.is_monotonic_increasing
    assert pd.Timestamp(start) <= bars.index[0] <= bars.index[-1] <= pd.Timestamp(end)
    assert set(bars["close"]) == set(ASSETS)
    actions = {"dividends": data["dividends"], "splits": data["splits"] + extra_splits}
    assert all(start <= item["record_date"] <= item["ex_date"] <= end for item in actions["dividends"])
    assert all(start <= item["date"] <= end for item in actions["splits"])
    observed = {(s["code"],s["date"]) for s in data["detected_split_jumps"]}
    assert observed == {(s["code"],s["date"]) for s in extra_splits}
    return bars, actions


def features(bars, actions):
    mark = bars["close"].ffill()
    cash, splits = mark*0, mark*0+1
    for event in actions["dividends"]:
        cash.loc[event["ex_date"], event["code"]] += event["per_share"]
    for event in actions["splits"]:
        splits.loc[event["date"], event["code"]] = event["ratio"]
    logret = np.log((mark+cash)*splits/mark.shift())
    price = np.exp(logret.fillna(0).cumsum()).where(mark.notna())
    by_group = pd.Series(ASSETS, name="group").reindex(mark.columns)
    market_move = logret.T.groupby(by_group).mean().T.median(axis=1)
    residual = logret.sub(market_move, axis=0)
    leg21, leg63, leg126 = (logret.rolling(i).sum() for i in (21,63,126))
    downside = np.sqrt(logret.clip(upper=0).pow(2).rolling(63).mean())
    relative = .2*leg21.rank(axis=1,pct=True)+.35*leg63.rank(axis=1,pct=True)+.45*leg126.rank(axis=1,pct=True)
    excess = (residual.rolling(63).sum()/residual.rolling(63).std()).rank(axis=1,pct=True)
    directional = (leg63/logret.abs().rolling(63).sum()).rank(axis=1,pct=True)
    new_high = (price/price.rolling(84).max()-1).rank(axis=1,pct=True)
    uptrend = price > price.rolling(84).mean()
    breadth = uptrend.where(price.rolling(84).mean().notna()).T.groupby(by_group).mean().T.mean(axis=1)
    liquidity = (bars["volume"]*bars["close"]).rolling(20,min_periods=18).median()
    gate = uptrend & leg63.gt(0) & bars["open"].notna() & liquidity.ge(5_000_000)
    factors = {
        "multi_horizon_strength": relative,
        "downside_efficiency": .55*(leg63/downside).rank(axis=1,pct=True) + .45*directional,
        "residual_strength": .65*excess + .35*relative,
        "breakout_quality": .5*relative + .25*directional + .25*new_high,
    }
    return {key: value.where(gate) for key,value in factors.items()}, breadth


def weights(scores, breadth, dates, params, phase):
    frame = pd.DataFrame(np.nan,index=dates,columns=scores.columns)
    for day in dates[phase::params.interval]:
        rank = scores.loc[day].dropna().sort_values(ascending=False,kind="stable")
        chosen = {}
        for code in rank.index:
            chosen.setdefault(ASSETS[code],code)
            if len(chosen) == params.slots:
                break
        nominal = params.gross * (.65 if params.breadth_switch and breadth.loc[day] < .50 else 1.)
        frame.loc[day] = 0.
        frame.loc[day,list(chosen.values())] = nominal/params.slots
    return frame


def training():
    bars, actions = load("train",TRAIN_SPLITS)
    scores, breadth = features(bars,actions)
    candidates = (Parameters(*t) for t in itertools.product(scores,(3,4),(.8,.95),(5,10,20),(False,True)))
    ranking, ledger = [], []
    for params in candidates:
        rows = []
        for tag, window in FOLDS.items():
            dates = bars.loc[slice(*window)].index
            for phase in params.phases:
                plan = weights(scores[params.factor],breadth,dates,params,phase)
                for case in CASES:
                    result, _, _ = simulate(bars,actions,plan,case)
                    row = {**asdict(params),"fold":tag,"phase":phase,"case":case,**stats(result)}
                    rows.append(row)
        ledger.extend(rows)
        frame = pd.DataFrame(rows)
        worst_return = float(frame.net_return.min())
        worst_dd = float(frame.max_drawdown.min())
        ranking.append({**asdict(params),"worst_return":worst_return,"worst_drawdown":worst_dd,
                        "lower_quartile":float(frame.net_return.quantile(.25)),
                        "median":float(frame.net_return.median()),
                        "qualified":worst_return >= -.05 and worst_dd >= -.15})
    rank = pd.DataFrame(ranking).sort_values(
        ["qualified","lower_quartile","worst_return","median"],ascending=False,kind="stable")
    rank.to_csv(ROOT/"training_ranking.csv",index=False)
    pd.DataFrame(ledger).to_csv(ROOT/"training_runs.csv",index=False)
    print(rank.head(10).to_string(index=False))
    qualified = rank[rank.qualified]
    if qualified.empty:
        return
    selected = qualified.iloc[0]
    spec = {key:selected[key].item() if isinstance(selected[key],np.generic) else selected[key]
            for key in Parameters.__annotations__}
    protocol = {"created_at":datetime.now(timezone.utc).isoformat(),"training_end":TRAIN_END,
                "strategy":spec,"primary_phase":0,"validation":VALIDATION,
                "target_net":.60,"max_drawdown":.15,"all_base_phases_nonnegative":True,"sha256":hashes()}
    with (ROOT/"lock.json").open("x",encoding="utf-8") as stream:
        json.dump(protocol,stream,indent=2)
    print(json.dumps(protocol,indent=2))


def validation():
    locked = json.loads((ROOT/"lock.json").read_text(encoding="utf-8"))
    assert locked["sha256"]==hashes() and locked["training_end"]==TRAIN_END
    params = Parameters(**locked["strategy"])
    old, old_events = load("train",TRAIN_SPLITS)
    verified = json.loads((ROOT/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
    new, new_events = load("validation",verified)
    events = {key:old_events[key]+new_events[key] for key in old_events}
    combined = pd.concat([old,new])
    scores,breadth = features(combined,events)
    rows, audits = [], {}
    for phase in params.phases:
        plan = weights(scores[params.factor],breadth,new.index,params,phase)
        shorter = combined.iloc[:-10]
        cutoff = shorter.index[-1].strftime("%Y-%m-%d")
        prefix = {"splits":[s for s in events["splits"] if s["date"]<=cutoff],
                  "dividends":[d for d in events["dividends"] if d["ex_date"]<=cutoff]}
        prefix_scores,prefix_breadth=features(shorter,prefix)
        pd.testing.assert_frame_equal(plan.iloc[:-10],
             weights(prefix_scores[params.factor],prefix_breadth,new.index[:-10],params,phase))
        for case in CASES:
            fitted, payouts, splits = simulate(new,new_events,plan,case)
            rows.append(dict(phase=phase,case=case,**stats(fitted)))
            audits[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],payouts,splits,CASES[case][0])
            if case=="base":
                for field in ("daily","trades","positions"):
                    fitted[field].to_csv(ROOT/f"phase{phase}_{field}.csv")
    frame = pd.DataFrame(rows)
    main = frame.query("phase == @locked['primary_phase'] and case == 'base'").iloc[0]
    thresholds = dict(primary_net=float(main.net_return), net_target_met=bool(main.net_return>=locked["target_net"]),
                      worst_dd=float(frame.max_drawdown.min()),
                      stability_pass=bool(frame.max_drawdown.min()>=-locked["max_drawdown"]
                                          and frame.query("case=='base'").net_return.ge(0).all()))
    frame.to_csv(ROOT/"validation_results.csv",index=False)
    (ROOT/"validation_audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    (ROOT/"validation_summary.json").write_text(json.dumps(thresholds,indent=2),encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(thresholds,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":training,"validate":validation}[parser.parse_args().stage]()
