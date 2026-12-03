"""Train on 2024–25, lock one ETF rule, and replay 2026 only for validation."""

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .backtest import BASE, CAPITAL, STRESS
from .collect import OUT
from .extended_data import GROUPS
from .goal_replay import SPLIT_SOURCES, audit, market_data, market_events
from .multifactor import stats


ROOT = OUT / "stability_2024_2025"
TRAIN_END = "2025-12-31"
VALIDATION = ("2026-01-01", "2026-11-30")
FOLDS = {
    "2024H2": ("2024-07-15", "2024-12-31"),
    "2025H1": ("2025-01-01", "2025-06-30"),
    "2025H2": ("2025-07-01", TRAIN_END),
}
GROUP = {**GROUPS,
         **{f"{code}.SH": "domestic equity" for code in
            ("512480", "515880", "512400", "516780", "562500",
             "512660", "512880", "515220", "512890", "512100", "516510")},
         "159928.SZ": "domestic equity", "513180.SH": "HK technology"}
CASES = {"base": (BASE, 1), "higher_cost": (STRESS, 1), "higher_cost_late_open": (STRESS, 2)}


@dataclass(frozen=True)
class Rule:
    factor: str
    slots: int
    gross: float
    step: int

    @property
    def phases(self):
        return tuple(self.step*i//4 for i in range(4))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare():
    ROOT.mkdir(exist_ok=True)
    frames = market_data()
    events, _ = market_events()
    for split, start, end in (("train", "2024-01-01", TRAIN_END), ("validation", *VALIDATION)):
        matrix = pd.concat({field: frame.loc[start:end, sorted(GROUP)] for field, frame in
                            zip(("open", "close", "volume"), frames)}, axis=1)
        matrix.to_csv(ROOT / f"{split}_bars.csv")
        actions = {
            "dividends": [asdict(e) for e in events if e.code in GROUP and start <= e.record_date <= end],
            "splits": [{"code": c, "date": d, "ratio": ratio, "source": source}
                       for (c, d), (ratio, source) in SPLIT_SOURCES.items() if c in GROUP and start <= d <= end],
        }
        (ROOT / f"{split}_actions.json").write_text(json.dumps(actions, indent=2), encoding="utf-8")
        print(split, len(matrix), len(matrix["close"].columns), matrix.index.min().date(), matrix.index.max().date())


def load(split):
    bars = pd.read_csv(ROOT / f"{split}_bars.csv", index_col=0, header=[0, 1], parse_dates=True)
    actions = json.loads((ROOT / f"{split}_actions.json").read_text(encoding="utf-8"))
    cutoff = TRAIN_END if split == "train" else VALIDATION[1]
    assert bars.index.max() <= pd.Timestamp(cutoff)
    assert all(e["ex_date"] <= cutoff for e in actions["dividends"])
    assert all(s["date"] <= cutoff for s in actions["splits"])
    return bars, actions


def score_inputs(bars, actions):
    mark = bars["close"].ffill()
    ratio = mark*0+1
    cash = mark*0
    for e in actions["dividends"]:
        cash.loc[e["ex_date"], e["code"]] += e["per_share"]
    for s in actions["splits"]:
        ratio.loc[s["date"], s["code"]] = s["ratio"]
    log_return = np.log((mark+cash)*ratio/mark.shift())
    total = np.exp(log_return.fillna(0).cumsum())
    gate = (total > total.rolling(120).mean()) & (total.pct_change(60) > 0) & bars["open"].notna()
    momentum = .5*total.pct_change(60).rank(axis=1, pct=True) + .5*total.pct_change(120).rank(axis=1, pct=True)
    path = log_return.rolling(60).sum() / log_return.abs().rolling(60).sum()
    sigma = log_return.rolling(60).std()
    return {
        "momentum": momentum.where(gate),
        "direction_efficiency": (.6*momentum + .4*path.rank(axis=1, pct=True)).where(gate),
        "risk_adjusted": (log_return.rolling(60).sum()/sigma).where(gate),
        "trend_pullback": (.6*momentum + .4*(-total.pct_change(5)).rank(axis=1, pct=True)).where(gate),
    }


def portfolio(scores, dates, rule, phase):
    targets = pd.DataFrame(np.nan, index=dates, columns=scores.columns)
    for day in dates[phase::rule.step]:
        ranked = scores.loc[day].dropna().sort_values(ascending=False, kind="stable")
        chosen = {}
        for code in ranked.index:
            chosen.setdefault(GROUP[code], code)
            if len(chosen) == rule.slots:
                break
        targets.loc[day] = 0.
        targets.loc[day, list(chosen.values())] = rule.gross/rule.slots
    return targets


def simulate(bars, actions, targets, case):
    dates = targets.index
    first, last = [stamp.strftime("%Y-%m-%d") for stamp in dates[[0,-1]]]
    events = [CashDistribution(**e) for e in actions["dividends"] if first <= e["record_date"] <= last]
    splits = [FundSplit(s["code"],s["date"],s["ratio"]) for s in actions["splits"] if first <= s["date"] <= last]
    close = bars["close"].loc[dates]
    opens = bars["open"].loc[dates]
    limits = pd.DataFrame(.1, index=dates, columns=close.columns)
    limits[["159915.SZ","588000.SH"]] = .20
    cost, lag = CASES[case]
    result = run_funds(opens, close, bars["volume"].loc[dates], targets, limits, events,
                       FundConfig(cost, initial_cash=CAPITAL, lag=lag, max_weight=1., gross_limit=1.,
                                  half_drawdown=2., exit_drawdown=2.), splits)
    return result, events, splits


def training_sources():
    paths = [Path(__file__), Path(__file__).resolve().parents[2] / "quantlab/core/fund_backtest.py",
             ROOT/"train_bars.csv", ROOT/"train_actions.json"]
    return {file.name: digest(file) for file in paths}


def train():
    bars, actions = load("train")
    scores = score_inputs(bars, actions)
    rules = [Rule(*args) for args in itertools.product(scores, (3,4), (.50,.75), (10,20))]
    rows, ranking = [], []
    for rule in rules:
        start = len(rows)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                weights = portfolio(scores[rule.factor], dates, rule, phase)
                for case in CASES:
                    fitted, _, _ = simulate(bars, actions, weights, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(fitted)))
        results = pd.DataFrame(rows[start:])
        worst_return = results.net_return.min()
        worst_dd = results.max_drawdown.min()
        ranking.append(dict(**asdict(rule), worst_return=worst_return, worst_drawdown=worst_dd,
                            median_return=results.net_return.median(), loss_fraction=results.net_return.lt(0).mean(),
                            training_gate=worst_return>=-.05 and worst_dd>=-.15))
    rank = pd.DataFrame(ranking).sort_values(
        ["training_gate","worst_return","worst_drawdown","median_return"], ascending=False, kind="stable")
    selected = rank.iloc[0]
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_end": TRAIN_END,
        "rule": {name: selected[name].item() if isinstance(selected[name], np.generic) else selected[name]
                 for name in Rule.__annotations__},
        "training_gate": bool(selected.training_gate),
        "training": {name: float(selected[name]) for name in
                     ("worst_return","worst_drawdown","median_return","loss_fraction")},
        "sha256": training_sources(),
    }
    with (ROOT/"locked_rule.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    rank.to_csv(ROOT/"training_ranking.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT/"training_runs.csv", index=False)
    print(rank.head(4).to_string(index=False))
    print(json.dumps(result, indent=2))


def validate():
    lock = json.loads((ROOT/"locked_rule.json").read_text(encoding="utf-8"))
    assert lock["training_end"] == TRAIN_END and lock["sha256"] == training_sources()
    rule = Rule(**lock["rule"])
    old, old_actions = load("train")
    new, new_actions = load("validation")
    bars = pd.concat([old, new])
    actions = {key: old_actions[key] + new_actions[key] for key in old_actions}
    scores = score_inputs(bars, actions)[rule.factor]
    dates = new.index
    rows, audits = [], {}
    for phase in rule.phases:
        weights = portfolio(scores, dates, rule, phase)
        truncated = score_inputs(bars.iloc[:-15], {
            "dividends": [e for e in actions["dividends"] if e["ex_date"] <= str(bars.index[-16].date())],
            "splits": [s for s in actions["splits"] if s["date"] <= str(bars.index[-16].date())],
        })[rule.factor]
        pd.testing.assert_frame_equal(weights.iloc[:-15], portfolio(truncated, dates[:-15], rule, phase))
        for case in CASES:
            fitted, events, splits = simulate(new, new_actions, weights, case)
            rows.append(dict(strategy="locked",phase=phase,case=case,**stats(fitted)))
            audits[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],events,splits,CASES[case][0])
            if case == "base":
                for field in ("daily","positions","trades"):
                    fitted[field].to_csv(ROOT/f"validation_phase{phase}_{field}.csv")
                weights.to_csv(ROOT/f"validation_phase{phase}_targets.csv")
    group_sizes = pd.Series(GROUP).value_counts()
    for allocation in sorted({.25, .50, rule.gross}):
        baseline = pd.DataFrame(np.nan,index=dates,columns=new["close"].columns)
        baseline.loc[dates[0]] = [allocation/len(group_sizes)/group_sizes[GROUP[c]] for c in baseline.columns]
        for case in CASES:
            fitted, _, _ = simulate(new,new_actions,baseline,case)
            rows.append(dict(strategy=f"buy_hold_{allocation:.2f}",phase=0,case=case,**stats(fitted)))
    result = pd.DataFrame(rows).drop_duplicates()
    (ROOT/"validation_audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    result.to_csv(ROOT/"validation_results.csv",index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","train","validate"))
    stage = parser.parse_args().stage
    {"prepare":prepare,"train":train,"validate":validate}[stage]()
