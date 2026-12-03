"""Evaluate trade-date financing pressure and crowding with disclosure delays."""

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
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_v7 import OUT as MARKET
from .stability_margin_data import OUT, load
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Allocation
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_v2_data import ROOT
from .stability_v3 import indicators


LAGS = (1, 2)
FAMILIES = ("price_control", "financing_pressure", "low_crowding", "pressure_and_crowding")


@dataclass(frozen=True)
class Rule:
    factor: str
    period: int
    slots: int
    budget: float

    @property
    def allocation(self):
        return Allocation(self.factor, self.period, self.slots, self.budget)


def hashes():
    f = Path(__file__).resolve()
    files = (f, f.with_name("stability_margin_data.py"), OUT/"train_margin_rows.csv", OUT/"train_coverage.csv",
             OUT/"training_ifind_sse_sample.json", OUT/"training_ifind_szse_sample.json",
             OUT/"training_ifind_reconciliation.csv", OUT/"raw_train_samples"/"159949.SZ.json",
             *sorted((OUT/"raw_train").glob("*.json")))
    return {**sources(), **{p.relative_to(f.parents[2]).as_posix(): digest(p) for p in files}}


def panels(data, bars):
    return {field: data.pivot(index="date", columns="code", values=field).reindex_like(bars["close"])
            for field in ("balance", "purchase", "repayment")}


def predictors(bars, events, data):
    pieces = panels(data, bars)
    price, corr, sigma = model(bars, events)
    _, _, logret, opening = indicators(bars, events)
    close = bars["close"]
    turnover = close * bars["volume"]
    pressure = (pieces["purchase"] - pieces["repayment"]).rolling(5).sum() / turnover.rolling(5).sum()
    crowding = pieces["balance"] / turnover.rolling(20, min_periods=18).median()
    price_move = logret.rolling(5).sum()
    plans = {}
    for lag in LAGS:
        pressure_known, crowding_known, trend_known = (table.shift(lag) for table in (pressure, crowding, price_move))
        active = price["momentum"].notna() & pressure_known.notna() & crowding_known.notna() & trend_known.notna()
        baseline = price["momentum"].where(active).rank(axis=1, pct=True)
        raw = pressure_known.where(active).rank(axis=1, pct=True)
        contemporaneous = trend_known.where(active).rank(axis=1, pct=True)
        unanticipated = (raw - contemporaneous).rank(axis=1, pct=True)
        room = (-crowding_known).where(active).rank(axis=1, pct=True)
        plans[lag] = {"price_control": baseline,
                      "financing_pressure": .65*baseline + .35*unanticipated,
                      "low_crowding": .65*baseline + .35*room,
                      "pressure_and_crowding": .60*baseline + .25*unanticipated + .15*room}
    return plans, corr, sigma, pieces, opening


def check_prefix(bars, events, data, full, n):
    last = str(bars.index[-n-1].date())
    known = {"splits": [e for e in events["splits"] if e["date"] <= last],
             "dividends": [e for e in events["dividends"] if e["ex_date"] <= last]}
    before = predictors(bars.iloc[:-n], known, data.loc[data.date.le(last)])
    for lag in LAGS:
        for name in FAMILIES:
            pd.testing.assert_frame_equal(full[0][lag][name].iloc[:-n], before[0][lag][name])
    np.testing.assert_array_equal(full[1][:-n], before[1])
    pd.testing.assert_frame_equal(full[2].iloc[:-n], before[2])
    return before


def account_check(parts):
    prior = parts["balance"].shift()
    difference = (parts["balance"] - prior - parts["purchase"] + parts["repayment"]).stack().dropna()
    observed = parts["balance"].notna().sum(axis=0)
    report = difference.groupby(level=1).agg(comparable="size", worst_difference=lambda x: x.abs().max(),
                                             nonzero=lambda x: x.abs().gt(1).sum())
    return report.join(observed.rename("observations"), how="outer")


def train():
    bars, events, _ = inputs("train")
    data = load("train")
    assert data.date.le(TRAIN_END).all()
    complete = predictors(bars, events, data)
    check_prefix(bars, events, data, complete, 29)
    scores, corr, sigma, parts, _ = complete
    audit_data = account_check(parts)
    audit_data.to_csv(OUT/"training_balance_identity.csv")
    rows = []
    for family, period, slots, budget in itertools.product(FAMILIES, (8, 16), (1, 2), (.19, .30)):
        rule = Rule(family, period, slots, budget)
        for lag, (fold, span) in itertools.product(LAGS, FOLDS.items()):
            dates = bars.loc[slice(*span)].index
            for phase in rule.allocation.phases:
                target = schedule(scores[lag][family], corr, sigma, dates, rule.allocation, phase)
                for case in CASES:
                    book, *_ = replay(bars, events, target, case)
                    rows.append(dict(**asdict(rule), disclosure_lag=lag, fold=fold, phase=phase,
                                     case=case, **stats(book)))
    replayed = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    keys = [*fields[1:], "disclosure_lag", "fold", "phase", "case"]
    benchmark = replayed.loc[replayed.factor.eq("price_control"), [*keys, "net_return", "max_drawdown"]]
    paired = replayed.merge(benchmark, on=keys, validate="many_to_one", suffixes=("", "_control"))
    paired["net_edge"] = paired.net_return - paired.net_return_control
    paired["quality_edge"] = paired.net_edge + paired.max_drawdown - paired.max_drawdown_control
    rank = paired.groupby(fields).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        median_exposure=("exposure", "median"), net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"))
    folds = paired.groupby([*fields, "fold"]).quality_edge.median()
    by_lag = paired.groupby([*fields, "disclosure_lag"]).quality_edge.median()
    rank["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    rank["worst_lag_edge"] = by_lag.groupby(level=fields).min()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
        rank.median_return.ge(.05) & rank.positive_folds.ge(2) & rank.worst_lag_edge.gt(0))
    rank = rank.reset_index().sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                                          ascending=False, kind="stable")
    paired.to_csv(OUT / "training_runs.csv", index=False)
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    folds.to_csv(OUT / "training_pairs_by_fold.csv")
    by_lag.to_csv(OUT / "training_pairs_by_lag.csv")
    top, proof = rank.iloc[0], hashes()
    print(rank.head(12).to_string(index=False), flush=True)
    if top.training_gate:
        rule = Rule(top.factor, int(top.period), int(top.slots), float(top.budget))
        with (OUT / "lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), margin_codes=sorted(data.code.unique()),
                           inputs=proof, training_end=TRAIN_END, phases=rule.allocation.phases, lags=LAGS,
                           cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()), stream, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=len(paired), passes=int(rank.training_gate.sum()),
                    outputs={p.name: digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"] == TRAIN_END and lock["inputs"] == hashes()
    assert tuple(lock["lags"]) == LAGS and tuple(lock["phases"]) == Rule(**lock["rule"]).allocation.phases
    assert lock["cases"] == list(CASES)
    return lock


def validation_inputs():
    lock = read_lock()
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    observations = load("validation")
    assert observations.date.between(*VALIDATION).all() and set(observations.code).issubset(lock["margin_codes"])
    assert sorted(load("train").code.unique()) == lock["margin_codes"]
    return Rule(**lock["rule"]), new.index, pd.concat([old, new]), {k: a[k] + b[k] for k in a}, pd.concat([load("train"), observations])


def validate():
    rule, dates, bars, events, observations = validation_inputs()
    features = predictors(bars, events, observations)
    prior = check_prefix(bars, events, observations, features, 23)
    rows, balances = [], {}
    for lag, phase in itertools.product(LAGS, rule.allocation.phases):
        weights = schedule(features[0][lag][rule.factor], features[1], features[2], dates, rule.allocation, phase)
        earlier = schedule(prior[0][lag][rule.factor], prior[1], prior[2], dates[:-23], rule.allocation, phase)
        pd.testing.assert_frame_equal(weights.iloc[:-23], earlier)
        weights.to_csv(OUT / f"lag{lag}_phase{phase}_targets.csv")
        for case in CASES:
            book, opened, close, distributions, splits = replay(bars, events, weights, case)
            rows.append(dict(disclosure_lag=lag, phase=phase, case=case, **stats(book)))
            balances[f"{lag}:{phase}:{case}"] = audit(book, opened, close, distributions, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT / f"lag{lag}_phase{phase}_{case}_{name}.csv")
    result = pd.DataFrame(rows)
    central = result.loc[result.disclosure_lag.eq(LAGS[0]) & result.phase.eq(0) & result.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json", OUT/"validation_margin_rows.csv",
             *sorted((OUT/"raw_validation").glob("*.json")))
    status = dict(reaches_60=bool(central.net_return >= .60),
                  stable=bool(result.net_return.min() >= 0 and result.max_drawdown.min() >= -.15),
                  validation_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    result.to_csv(OUT / "validation_2026.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(balances, indent=2), encoding="utf-8")
    (OUT / "validation_gate.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(result.to_string(index=False))
    print({field: status[field] for field in ("reaches_60", "stable")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
