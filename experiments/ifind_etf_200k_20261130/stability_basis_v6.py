"""Test whether separating IOPV strength from the market price helps ETF rotation."""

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
from .stability_basis_data import CODES, OUT
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS, ROOT


SIGNALS = ("price", "premium_cap", "reference_trend", "premium_surge", "reference_and_surge")


@dataclass(frozen=True)
class Rule:
    signal: str
    interval: int
    slots: int
    gross: float

    @property
    def phases(self):
        return tuple(self.interval * i // 4 for i in range(4))


def signature():
    here = Path(__file__).resolve()
    root = here.parents[2]
    files = [here, *(here.with_name(f"{name}.py") for name in
                    ("stability_basis_data", "collect_iopv", "stability", "stability_v2",
                     "stability_v2_data", "backtest", "multifactor", "goal_replay")),
             root/"quantlab/core/fund_backtest.py", root/"quantlab/core/fund_dividends.py",
             ROOT/"train_bars.csv", ROOT/"train_events_candidates.json", OUT/"train_basis.csv"]
    archive = sorted((OUT/"raw_train").glob("*.json"))
    assert len(archive) == 12 * len(CODES)
    return {str(path.relative_to(root)).replace("\\", "/"): digest(path) for path in [*files, *archive]}


def basis_panel(stage):
    df = pd.read_csv(OUT / f"{stage}_basis.csv", parse_dates=["date"])
    start, end = ("2024-01-01", TRAIN_END) if stage == "train" else VALIDATION
    assert df.date.between(start, end).all() and set(df.code) == set(CODES)
    return df.pivot(index="date", columns="code", values="basis")


def factors(bars, actions, panel):
    mark = bars["close"].ffill()
    cash, split = mark * 0, mark * 0 + 1
    for event in actions["dividends"]:
        cash.loc[event["ex_date"],event["code"]] += event["per_share"]
    for event in actions["splits"]:
        split.loc[event["date"],event["code"]] = event["ratio"]
    returns = np.log((mark + cash) * split / mark.shift())
    total = returns.fillna(0).cumsum().where(mark.notna())
    liquid = (bars["close"] * bars["volume"]).rolling(20, min_periods=18).median().ge(5_000_000)
    gate = liquid & bars["close"].notna() & total.gt(total.rolling(84).mean()) & total.diff(63).gt(0)
    raw_basis = np.log1p(panel.reindex(total.index))
    rich = (raw_basis - raw_basis.shift().rolling(63,min_periods=45).median()).clip(lower=0).shift()
    premium = raw_basis.shift()
    refs = total[list(CODES)] - raw_basis

    def trend(matrix):
        return .4 * matrix.diff(21) + .6 * matrix.diff(63)

    asset_score = trend(total)
    # Use the prior-session IOPV in both the trend and premium legs.
    # Give the price and reference legs the same signal date when computing their difference.
    cross = list(CODES)
    ref_delta = (trend(refs) - asset_score[cross]).shift()
    score = {
        "price": asset_score,
        "premium_cap": asset_score.assign(**{c: asset_score[c].where(premium[c].le(np.log1p(.05)))
                                             for c in cross}),
        "reference_trend": asset_score.assign(**{c: asset_score[c] + ref_delta[c] for c in cross}),
        "premium_surge": asset_score.assign(**{c: asset_score[c] - 1.5 * rich[c] for c in cross}),
        "reference_and_surge": asset_score.assign(**{c: asset_score[c] + .5 * ref_delta[c] - rich[c]
                                                     for c in cross}),
    }
    return {name: table.where(gate) for name, table in score.items()}


def targets(scores, dates, rule, phase):
    sleeve = []
    for offset in sorted((phase, (phase + rule.interval // 2) % rule.interval)):
        weights = pd.DataFrame(np.nan,index=dates,columns=scores.columns)
        for day in dates[offset::rule.interval]:
            ranked = scores.loc[day].dropna().sort_values(ascending=False,kind="stable")
            chosen = {}
            for code in ranked.index:
                chosen.setdefault(ASSETS[code], code)
                if len(chosen) == rule.slots:
                    break
            weights.loc[day] = 0.
            weights.loc[day,list(chosen.values())] = rule.gross / rule.slots
        sleeve.append(weights)
    updated = sleeve[0].notna().any(axis=1) | sleeve[1].notna().any(axis=1)
    return (.5 * (sleeve[0].ffill().fillna(0) + sleeve[1].ffill().fillna(0))).where(updated,axis=0)


def check_prefix(bars, actions, panel, scores, remove):
    cutoff = str(bars.index[-remove-1].date())
    events = {
        "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff],
        "splits": [e for e in actions["splits"] if e["date"] <= cutoff],
    }
    prefix = factors(bars.iloc[:-remove],events,panel.loc[:cutoff])
    for name in scores:
        pd.testing.assert_frame_equal(scores[name].iloc[:-remove],prefix[name])


def train():
    bars, actions = load("train", TRAIN_SPLITS)
    basis = basis_panel("train")
    scores = factors(bars, actions, basis)
    check_prefix(bars, actions, basis, scores, 35)
    records = []
    for signal, interval, slots, gross in itertools.product(SIGNALS,(10,20),(2,3),(.65,.80,.95)):
        rule = Rule(signal,interval,slots,gross)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                orders = targets(scores[rule.signal],dates,rule,phase)
                for case in CASES:
                    fitted, _, _ = simulate(bars,actions,orders,case)
                    records.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(fitted)))
    data = pd.DataFrame(records)
    fields = list(Rule.__annotations__)
    match = [*fields[1:], "fold","phase","case"]
    control = data.loc[data.signal.eq("price"), [*match,"net_return","max_drawdown"]].rename(
        columns={"net_return":"control_return","max_drawdown":"control_drawdown"})
    paired = data.merge(control,on=match,validate="many_to_one")
    paired["return_delta"] = paired.net_return - paired.control_return
    paired["risk_adjusted_delta"] = paired.return_delta + paired.max_drawdown - paired.control_drawdown
    rank = paired.groupby(fields,sort=False).agg(
        worst_return=("net_return","min"), q25_return=("net_return",lambda x: x.quantile(.25)),
        median_return=("net_return","median"), worst_drawdown=("max_drawdown","min"),
        median_increment=("risk_adjusted_delta","median"), return_increment=("return_delta","median"))
    by_fold = paired.groupby([*fields,"fold"],sort=False).agg(
        delta=("risk_adjusted_delta","median"), raw_delta=("return_delta","median"))
    rank["positive_folds"] = by_fold.delta.gt(0).groupby(level=fields).sum()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15)
                             & rank.median_increment.gt(0) & rank.positive_folds.ge(2))
    rank = rank.reset_index().sort_values(
        ["training_gate","q25_return","worst_drawdown","median_increment","median_return"],ascending=False,kind="stable")
    paired.to_csv(OUT/"training_runs.csv",index=False)
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    by_fold.to_csv(OUT/"training_factor_by_fold.csv")
    print(rank.head(12).to_string(index=False))
    selected = rank.iloc[0]
    if selected.training_gate:
        rule = Rule(selected.signal,int(selected.interval),int(selected.slots),float(selected.gross))
        with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(locked_at=datetime.now(timezone.utc).isoformat(), training_end=TRAIN_END,
                           rule=asdict(rule), phases=rule.phases, cases=list(CASES), sha256=signature()),
                      stream,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"] == TRAIN_END and lock["sha256"] == signature()
    assert tuple(lock["phases"]) == Rule(**lock["rule"]).phases and lock["cases"] == list(CASES)
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old, old_actions = load("train",TRAIN_SPLITS)
    path = ROOT/"validation_verified_new_splits.json"
    new, new_actions = load("validation",json.loads(path.read_text(encoding="utf-8")))
    bars = pd.concat([old,new])
    actions = {k: old_actions[k] + new_actions[k] for k in old_actions}
    basis = pd.concat([basis_panel("train"),basis_panel("validation")])
    scores = factors(bars,actions,basis)
    check_prefix(bars,actions,basis,scores,15)
    records, audits = [], {}
    for phase in rule.phases:
        orders = targets(scores[rule.signal],new.index,rule,phase)
        pd.testing.assert_frame_equal(
            orders.iloc[:-15],targets(scores[rule.signal].iloc[:-15],new.index[:-15],rule,phase))
        for case in CASES:
            result, events, splits = simulate(new,new_actions,orders,case)
            records.append(dict(phase=phase,case=case,**stats(result)))
            audits[f"{phase}:{case}"] = audit(result,new["open"],new["close"],events,splits,CASES[case][0])
            for ledger in ("daily","trades","positions"):
                result[ledger].to_csv(OUT/f"phase{phase}_{case}_{ledger}.csv")
        orders.to_csv(OUT/f"phase{phase}_targets.csv")
    data = pd.DataFrame(records)
    data.to_csv(OUT/"validation_2026.csv",index=False)
    primary = data.loc[data.phase.eq(0) & data.case.eq("base")].iloc[0]
    gate = dict(reaches_60=bool(primary.net_return >= .60),
                stable=bool(data.net_return.min() >= 0 and data.max_drawdown.min() >= -.15),
                validation_inputs={p.name:digest(p) for p in
                                   (OUT/"validation_basis.csv",ROOT/"validation_bars.csv",
                                    ROOT/"validation_events_candidates.json",path)})
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
