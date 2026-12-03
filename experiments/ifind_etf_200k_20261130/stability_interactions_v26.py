"""Chronological tree ranking with ETF duplicate-exposure weights."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_data import MIN_NOTIONAL
from .stability_broad_v7 import OUT as MARKET
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "factor_interactions_v26"
HORIZONS = (10, 20)
FAMILIES = ("price", "additive", "interactions", "hybrid")
DEPTH = {"additive": 1, "interactions": 2, "hybrid": 2}


@dataclass(frozen=True)
class Rule:
    family: str
    horizon: int
    slots: int
    budget: float

    @property
    def allocation(self):
        return Entry(self.family, self.horizon, self.slots, self.budget)


def hashes():
    p = Path(__file__).resolve()
    return {**sources(), p.relative_to(p.parents[2]).as_posix(): digest(p)}


def features(bars, actions):
    base, corr, vol = model(bars, actions)
    _, _, returns, _ = indicators(bars, actions)
    close = bars["close"]
    amount = close * bars["volume"]
    liquid = amount.rolling(20, min_periods=18).median().ge(MIN_NOTIONAL) & close.notna()
    growth = returns.rolling(63).sum()
    level = returns.fillna(0).cumsum()
    r_short = returns.rolling(5).sum()
    r_medium = returns.rolling(21).sum()
    partial = np.log(close/bars["open"])
    relative = returns.sub(returns.where(liquid).median(axis=1), axis=0)
    flow = np.log(amount/amount.rolling(20, min_periods=18).median().shift()).clip(-1.5, 1.5)
    raw = {
        "long_momentum": growth,
        "medium_momentum": r_medium,
        "short_momentum": r_short,
        "efficiency": growth / returns.abs().rolling(63).sum(),
        "near_peak": level-level.rolling(63).max(),
        "volatility_ratio": returns.rolling(10).std()/returns.rolling(63).std(),
        "active_turnover": (np.sign(returns)*flow).rolling(10).mean(),
        "intraday_strength": (2*partial-returns).rolling(10).sum(),
        "relative_trend": relative.rolling(21).sum(),
    }
    gate = base["momentum"].notna()
    signals = {name: frame.where(gate & np.isfinite(frame)).rank(axis=1, pct=True) for name, frame in raw.items()}
    breadth = r_medium.gt(0).astype(float).where(liquid & r_medium.notna()).mean(axis=1)
    signals["market_breadth"] = pd.DataFrame(np.broadcast_to(breadth.to_numpy()[:, None], close.shape),
                                             index=close.index, columns=close.columns)
    arr = np.stack([m.to_numpy() for m in signals.values()], axis=2)
    price = base["persistent_extension"].where(np.isfinite(arr).all(axis=2))
    return tuple(signals), arr, price, corr, vol


def holding_returns(bars, actions, horizon):
    opened = bars["open"]
    split, dividends = opened.fillna(0)*0+1, opened.fillna(0)*0
    for event in actions["splits"]:
        split.at[pd.Timestamp(event["date"]), event["code"]] = event["ratio"]
    for event in actions["dividends"]:
        stamp = pd.Timestamp(event["ex_date"])
        record = pd.Timestamp(event["record_date"])
        assert opened.index[opened.index.get_loc(stamp)-1] == record
        dividends.at[stamp, event["code"]] += event["per_share"]
    factor = split.cumprod()
    payable = (dividends*factor).cumsum()
    unit_open = opened*factor
    cash = payable.shift(-horizon-1) - payable.shift(-1)
    gross = (unit_open.shift(-horizon-1)+cash)/unit_open.shift(-1)
    end = pd.Series(opened.index, index=opened.index).shift(-horizon-1)
    return gross-1, end


def labeled(info, gains, end, cutoff):
    fields, arr, price, corr, _ = info
    raw = gains.to_numpy()
    allowed = (price.notna() & gains.notna()).to_numpy()
    x, y, w, dates = [], [], [], []
    for j in np.flatnonzero(end.lt(cutoff)):
        use = np.flatnonzero(allowed[j])
        if len(use) < 8:
            continue
        relative = 1 / (corr[j][np.ix_(use, use)] >= .85).sum(axis=1)
        relative /= relative.sum()
        _, rank_index = np.unique(raw[j, use], return_inverse=True)
        masses = np.bincount(rank_index, weights=relative)
        labels = (np.cumsum(masses) - .5*masses)[rank_index]
        x.append(arr[j, use])
        y.append(labels)
        w.append(relative)
        dates.append(j)
    values, target, weights = np.concatenate(x), np.concatenate(y), np.concatenate(w)
    assert len(dates) >= 30 and np.isfinite(values).all() and np.isfinite(target).all()
    details = dict(cutoff=pd.Timestamp(cutoff).strftime("%Y-%m-%d"),
                   first_signal=price.index[dates[0]].strftime("%Y-%m-%d"),
                   last_signal=price.index[dates[-1]].strftime("%Y-%m-%d"),
                   last_exit=end.iloc[dates[-1]].strftime("%Y-%m-%d"),
                   dates=len(dates), observations=len(target), feature_names=list(fields))
    return values, target, weights/weights.mean(), details


def fit(dataset, depth):
    x, y, w, brief = dataset
    params = dict(objective="regression", max_depth=depth, num_leaves=2**depth,
                  min_data_in_leaf=max(32, int(.04*len(y))), lambda_l2=6.,
                  learning_rate=.05, num_threads=1, seed=2025,
                  deterministic=True, force_col_wise=True, verbosity=-1)
    data = lgb.Dataset(x, label=y, weight=w, feature_name=brief["feature_names"])
    return lgb.train(params, data, num_boost_round=48)


def forecast(info, booster):
    fields, values, prices, _, _ = info
    available = prices.notna().to_numpy()
    fitted = np.full(prices.shape, np.nan)
    assert list(fields) == booster.feature_name()
    fitted[available] = booster.predict(values[available], num_threads=1)
    return pd.DataFrame(fitted, index=prices.index, columns=prices.columns)


def ranking(info, family, boosters):
    base = info[2]
    if family == "price":
        return base
    result = forecast(info, boosters[DEPTH[family]])
    if family == "hybrid":
        return .5*base.rank(axis=1, pct=True)+.5*result.rank(axis=1, pct=True)
    return result


def prefix(bars, actions, info):
    cutoff = bars.index[-28].strftime("%Y-%m-%d")
    local = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    prior = features(bars.iloc[:-27], local)
    assert prior[0] == info[0]
    for idx in (1, 3):
        np.testing.assert_array_equal(info[idx][:-27], prior[idx])
    for idx in (2, 4):
        pd.testing.assert_frame_equal(info[idx].iloc[:-27], prior[idx])
    return prior


def train():
    OUT.mkdir(exist_ok=True)
    bars, actions, _ = inputs("train")
    info = features(bars, actions)
    prefix(bars, actions, info)
    _, _, priced, corr, vol = info
    assert priced.index[-1] == pd.Timestamp(TRAIN_END)
    rows, notes, predictions = [], [], []
    labels = {h: holding_returns(bars, actions, h) for h in HORIZONS}
    for horizon, (fold, span) in itertools.product(HORIZONS, FOLDS.items()):
        gains, end = labels[horizon]
        training = labeled(info, gains, end, pd.Timestamp(span[0]))
        dates = bars.loc[slice(*span)].index
        estimators = {depth: fit(training, depth) for depth in (1, 2)}
        for depth, estimator in estimators.items():
            name = f"training_{horizon}_{fold}_depth{depth}.model"
            (OUT/name).write_text(estimator.model_to_string(), encoding="utf-8")
            notes.append(dict(horizon=horizon, fold=fold, depth=depth, file=name, **training[-1]))
        for family in FAMILIES:
            score = ranking(info, family, estimators)
            for day in dates[:-horizon-1:horizon+1]:
                sample = pd.DataFrame({"score": score.loc[day], "return": gains.loc[day]}).dropna()
                if len(sample) >= 8:
                    ranked = sample.rank()
                    predictions.append(dict(fold=fold, horizon=horizon, family=family, date=day,
                                            etfs=len(sample), ic=ranked.score.corr(ranked["return"])))
            for slots, budget in itertools.product((1, 2), (.22, .35)):
                rule = Rule(family, horizon, slots, budget)
                for phase in rule.allocation.phases:
                    plan = schedule(score, corr, vol, dates, rule.allocation, phase)
                    for case in CASES:
                        book, *_ = replay(bars, actions, plan, case)
                        rows.append(dict(**asdict(rule), phase=phase, fold=fold, case=case, **stats(book)))
    result = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    match = [*fields[1:], "phase", "fold", "case"]
    paired = result
    for tag in ("price", "additive"):
        reference = result.loc[result.family.eq(tag), [*match, "net_return", "max_drawdown"]]
        paired = paired.merge(reference, on=match, validate="many_to_one", suffixes=("", f"_{tag}"))
        paired[f"net_edge_{tag}"] = paired.net_return-paired[f"net_return_{tag}"]
        paired[f"edge_{tag}"] = paired[f"net_edge_{tag}"]+paired.max_drawdown-paired[f"max_drawdown_{tag}"]
    folds = paired.groupby([*fields, "fold"]).edge_price.median()
    rank = paired.groupby(fields).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        net_vs_price=("net_edge_price", "median"), quality_price=("edge_price", "median"),
        quality_additive=("edge_additive", "median"))
    rank["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    rank = rank.reset_index()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05) &
        rank.quality_price.gt(0) & rank.positive_folds.ge(2) &
        (rank.family.eq("additive") | rank.quality_additive.gt(0)))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    paired.to_csv(OUT/"training_runs.csv", index=False)
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    folds.to_csv(OUT/"training_quality_by_fold.csv")
    pd.DataFrame(predictions).to_csv(OUT/"training_prediction_windows.csv", index=False)
    (OUT/"training_fits.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    proof = hashes()
    print(rank.head(12).to_string(index=False), flush=True)
    top = rank.iloc[0]
    if top.training_gate:
        rule = Rule(top.family, int(top.horizon), int(top.slots), float(top.budget))
        estimation = labeled(info, *labels[rule.horizon], pd.Timestamp(VALIDATION[0]))
        estimator = fit(estimation, DEPTH[rule.family])
        path = OUT/"frozen.model"
        path.write_text(estimator.model_to_string(), encoding="utf-8")
        reloaded = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
        pd.testing.assert_frame_equal(forecast(info, estimator), forecast(info, reloaded))
        with (OUT/"lock.json").open("x", encoding="utf-8") as f:
            json.dump(dict(rule=asdict(rule), inputs=proof, model_sha256=digest(path), library=lgb.__version__,
                           fit=estimation[-1], codes=list(priced), train_end=TRAIN_END,
                           phases=rule.allocation.phases, cases=list(CASES),
                           locked_at=datetime.now(timezone.utc).isoformat()), f, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=len(result), passes=int(rank.training_gate.sum()),
                    outputs={p.name:digest(p) for p in sorted(OUT.glob("training_*"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["train_end"] == TRAIN_END and lock["inputs"] == hashes()
    assert lock["model_sha256"] == digest(OUT/"frozen.model") and lock["library"] == lgb.__version__
    assert lock["fit"]["last_exit"] <= TRAIN_END and lock["cases"] == list(CASES)
    assert tuple(lock["phases"]) == Rule(**lock["rule"]).allocation.phases
    return lock


def validation_inputs():
    lock = read_lock()
    train_bars, a, _ = inputs("train")
    test_bars, b, _ = inputs("validation")
    assert test_bars.index[-1] == pd.Timestamp(VALIDATION[1]) and list(test_bars["close"]) == lock["codes"]
    bars = pd.concat([train_bars, test_bars])
    actions = {k:a[k]+b[k] for k in a}
    rule = Rule(**lock["rule"])
    estimator = lgb.Booster(model_str=(OUT/"frozen.model").read_text(encoding="utf-8"))
    return rule, test_bars.index, bars, actions, estimator


def validate():
    rule, dates, bars, actions, estimator = validation_inputs()
    info = features(bars, actions)
    earlier = prefix(bars, actions, info)
    booster = {DEPTH[rule.family]: estimator}
    full = ranking(info, rule.family, booster)
    prior = ranking(earlier, rule.family, booster)
    pd.testing.assert_frame_equal(full.iloc[:-27], prior)
    records, checks = [], {}
    for phase in rule.allocation.phases:
        target = schedule(full, info[3], info[4], dates, rule.allocation, phase)
        short = schedule(prior, earlier[3], earlier[4], dates[:-27], rule.allocation, phase)
        pd.testing.assert_frame_equal(target.iloc[:-27], short)
        target.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, marked, distributions, splits = replay(bars, actions, target, case)
            records.append(dict(phase=phase, case=case, **stats(book)))
            checks[f"{phase}:{case}"] = audit(book, opened, marked, distributions, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT/f"phase{phase}_{case}_{name}.csv")
    table = pd.DataFrame(records)
    main = table.loc[table.phase.eq(0)&table.case.eq("base")].iloc[0]
    archives = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
                MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
                MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
                ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(table.net_return.min() >= 0 and table.max_drawdown.min() >= -.15),
                validation_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in archives})
    table.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
