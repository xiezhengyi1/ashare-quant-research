"""Fit an overseas-index tilt using fully observed pre-cutoff ETF returns."""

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
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Allocation
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_overseas_data import OUT, SERIES, load
from .stability_v2_data import ROOT
from .stability_v3 import indicators


WINDOWS = (5, 15)
HORIZONS = (5, 10)
FAMILIES = ("price_control", "overseas_tilt", "overseas_confirmation")


@dataclass(frozen=True)
class Rule:
    factor: str
    us_window: int
    label_days: int
    period: int
    slots: int

    @property
    def allocation(self):
        return Allocation(self.factor, self.period, self.slots, .30)


def hashes():
    p = Path(__file__).resolve()
    extra = (p, p.with_name("stability_overseas_data.py"), OUT/"train_external_close.csv",
             OUT/"training_ifind_close_probe.json", OUT/"training_close_reconciliation.csv",
             *(OUT/"raw_train"/f"{name}.csv" for name in SERIES))
    return {**sources(), **{f.relative_to(p.parents[2]).as_posix(): digest(f) for f in extra}}


def aligned_inputs(panel, dates, window):
    levels = np.log(panel)
    change = levels.diff(window)
    factors = change.assign(market=change.SP500, tech=change.NASDAQ100-change.SP500,
                            semis=change.NASDAQSOX-change.NASDAQ100, volatility=-change.VIXCLS)
    features = factors[["market", "tech", "semis", "volatility"]].copy()
    features["observation_date"] = panel.index
    local_evening = panel.index + pd.Timedelta(hours=23, minutes=59, seconds=59)
    features["known_after"] = local_evening.tz_localize("America/New_York").tz_convert("UTC")
    signal_time = (dates + pd.Timedelta(hours=15)).tz_localize("Asia/Shanghai").tz_convert("UTC")
    left = pd.DataFrame({"signal_date": dates, "signal_close": signal_time})
    joined = pd.merge_asof(left, features.reset_index(drop=True),
                           left_on="signal_close", right_on="known_after",
                           allow_exact_matches=False).set_index("signal_date").rename_axis(dates.name)
    seen = joined.known_after.notna()
    assert joined.loc[seen, "known_after"].lt(joined.loc[seen, "signal_close"]).all()
    assert joined.loc[seen, "observation_date"].lt(joined.index[seen]).all()
    covariates = joined[["market", "tech", "semis", "volatility"]]
    return covariates, joined


def fit(matrix, adjusted_open, cutoff, days):
    end = pd.Series(adjusted_open.index, index=adjusted_open.index).shift(-days-1)
    forward = np.log(adjusted_open.shift(-days-1) / adjusted_open.shift(-1))
    relative = forward.sub(forward.median(axis=1), axis=0)
    x = matrix.loc[end.lt(pd.Timestamp(cutoff))].dropna().tail(189)
    center, scale = x.mean(), x.std()
    z = ((x-center)/scale).clip(-3, 3).to_numpy()
    y = relative.loc[x.index]
    coefs, counts = {}, {}
    for name in y:
        seen = y[name].notna().to_numpy()
        n = int(seen.sum())
        if n < 63:
            continue
        design, labels = z[seen], y[name].to_numpy()[seen]
        design = design - design.mean(axis=0)
        labels = labels - labels.mean()
        beta = np.linalg.solve(design.T @ design/n + .35*np.eye(z.shape[1]), design.T @ labels/n)
        coefs[name] = beta.tolist()
        counts[name] = n
    return dict(cutoff=cutoff, last_label_date=str(end.loc[x.index].max().date()), input_days=len(x),
                center=center.to_dict(), scale=scale.to_dict(), coefficients=coefs, counts=counts)


def ranking(price, matrix, estimator):
    z = ((matrix-pd.Series(estimator["center"]))/pd.Series(estimator["scale"])).clip(-3, 3)
    beta = pd.DataFrame(estimator["coefficients"], index=z.columns)
    extrapolation = (z @ beta).reindex_like(price)
    active = price.notna() & extrapolation.notna()
    price_rank = price.where(active).rank(axis=1, pct=True)
    relative_rank = extrapolation.where(active).rank(axis=1, pct=True)
    combined = .60*price_rank + .40*relative_rank
    return {"price_control": price_rank, "overseas_tilt": combined,
            "overseas_confirmation": combined.where(extrapolation.gt(0))}


def train():
    bars, events, _ = inputs("train")
    us = load("train")
    factors, corr, vol = model(bars, events)
    _, _, _, opened = indicators(bars, events)
    earlier_us = us.loc[:bars.index[-30]]
    windows = {}
    for window in WINDOWS:
        x, trace = aligned_inputs(us, bars.index, window)
        prior, _ = aligned_inputs(earlier_us, bars.index[:-30], window)
        pd.testing.assert_frame_equal(x.iloc[:-30], prior)
        trace.to_csv(OUT / f"training_signal_availability_{window}.csv")
        windows[window] = x
    rows, estimation = [], {}
    for window, horizon, (fold, span) in itertools.product(WINDOWS, HORIZONS, FOLDS.items()):
        x = windows[window]
        estimator = fit(x, opened, span[0], horizon)
        estimation[f"{window}:{horizon}:{fold}"] = estimator
        eligible_dates = bars.loc[slice(*span)].index
        scores = ranking(factors["momentum"], x, estimator)
        for family, period, slots in itertools.product(FAMILIES, (8, 16), (1, 2)):
            rule = Rule(family, window, horizon, period, slots)
            for phase in rule.allocation.phases:
                weights = schedule(scores[family], corr, vol, eligible_dates, rule.allocation, phase)
                for case in CASES:
                    book, *_ = replay(bars, events, weights, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    outcomes = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    keys = [*fields[1:], "fold", "phase", "case"]
    reference = outcomes.loc[outcomes.factor.eq("price_control"), [*keys, "net_return", "max_drawdown", "exposure"]]
    paired = outcomes.merge(reference, on=keys, validate="many_to_one", suffixes=("", "_control"))
    paired["edge"] = paired.net_return - paired.net_return_control
    paired["quality_edge"] = paired.edge + paired.max_drawdown - paired.max_drawdown_control
    rank = paired.groupby(fields).agg(worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda v: v.quantile(.25)),
        net_edge=("edge", "median"), quality_edge=("quality_edge", "median"))
    folds = paired.groupby([*fields, "fold"]).quality_edge.median()
    rank["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
        rank.median_return.ge(.05) & rank.quality_edge.gt(0) & rank.positive_folds.ge(2))
    rank = rank.reset_index().sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                                          ascending=False, kind="stable")
    paired.to_csv(OUT / "training_runs.csv", index=False)
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    folds.to_csv(OUT / "training_pair_by_fold.csv")
    (OUT / "training_fold_models.json").write_text(json.dumps(estimation, indent=2), encoding="utf-8")
    print(rank.head(12).to_string(index=False), flush=True)
    top = rank.iloc[0]
    fingerprint = hashes()
    if top.training_gate:
        rule = Rule(top.factor, int(top.us_window), int(top.label_days), int(top.period), int(top.slots))
        estimation_final = fit(windows[rule.us_window], opened, VALIDATION[0], rule.label_days)
        with (OUT / "lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), estimator=estimation_final, codes=list(bars["close"]),
                           inputs=fingerprint, training_end=TRAIN_END, phases=rule.allocation.phases,
                           cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()), stream, indent=2)
    outputs = [*OUT.glob("training_*.csv"), OUT/"training_fold_models.json"]
    manifest = dict(inputs=fingerprint, rules=len(rank), replays=len(paired), passes=int(rank.training_gate.sum()),
                    outputs={p.name: digest(p) for p in outputs})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    assert lock["inputs"] == hashes() and lock["training_end"] == TRAIN_END
    rule = Rule(**lock["rule"])
    assert tuple(lock["phases"]) == rule.allocation.phases and lock["cases"] == list(CASES)
    estimator = lock["estimator"]
    assert estimator["cutoff"] == VALIDATION[0] and estimator["last_label_date"] <= TRAIN_END
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old, old_actions, _ = inputs("train")
    new, actions, _ = inputs("validation")
    assert list(new["close"]) == lock["codes"] and new.index[-1] == pd.Timestamp(VALIDATION[1])
    bars = pd.concat([old, new])
    events = {k: old_actions[k] + actions[k] for k in old_actions}
    us = pd.concat([load("train"), load("validation")])
    x, trace = aligned_inputs(us, bars.index, rule.us_window)
    trace.loc[new.index].to_csv(OUT / "validation_signal_availability.csv")
    price, corr, vol = model(bars, events)
    fitted = ranking(price["momentum"], x, lock["estimator"])[rule.factor]
    rows, checks = [], {}
    for phase in rule.allocation.phases:
        weights = schedule(fitted, corr, vol, new.index, rule.allocation, phase)
        weights.to_csv(OUT / f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, close, distributions, splits = replay(bars, events, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            checks[f"{phase}:{case}"] = audit(book, opened, close, distributions, splits, CASES[case][0])
            for table in ("daily", "trades", "positions", "dividends"):
                book[table].to_csv(OUT / f"phase{phase}_{case}_{table}.csv")
    data = pd.DataFrame(rows)
    main = data.loc[data.phase.eq(0) & data.case.eq("base")].iloc[0]
    files = (
        ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
        MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
        MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
        ROOT/"validation_verified_new_splits.json", OUT/"validation_external_close.csv",
        *(OUT/"raw_validation"/f"{name}.csv" for name in SERIES),
    )
    verdict = dict(reaches_60=bool(main.net_return >= .60),
                   stable=bool(data.net_return.min() >= 0 and data.max_drawdown.min() >= -.15),
                   validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in files})
    data.to_csv(OUT / "validation_2026.csv", index=False)
    (OUT / "validation_gate.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[cli.parse_args().stage]()
