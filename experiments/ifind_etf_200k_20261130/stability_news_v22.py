"""Test whether official news dates add value to U.S. risk-off signals."""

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
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule, sources
from .stability_news_data import OUT, load, us_closes
from .stability_overseas_data import OUT as US_ARCHIVE
from .stability_v2_data import ROOT


SIGNALS = ("persistent_extension", "acceleration")
CONFIGS = (("original", 0), *itertools.product(("calendar", "market", "news"), (3, 6)))


@dataclass(frozen=True)
class Rule:
    signal: str
    slots: int
    overlay: str
    hold: int

    @property
    def entry(self):
        return Entry(self.signal, 16, self.slots, .25)


def hashes():
    path = Path(__file__).resolve()
    files = (path, path.with_name("stability_news_data.py"), path.with_name("stability_overseas_data.py"),
             OUT/"train_release_calendar.csv", US_ARCHIVE/"train_external_close.csv",
             *sorted((OUT/"raw_train").glob("*")))
    return {**sources(), **{p.relative_to(path.parents[2]).as_posix(): digest(p) for p in files}}


def news_states(prices, calendar, dates):
    returns = np.log(prices).diff()
    scale = returns.rolling(63, min_periods=50).std().shift()
    relative = returns / scale
    severity = (.5*relative.SP500-.5*relative.VIXCLS).rename("price_shock")
    down = (relative.SP500.lt(0) & relative.VIXCLS.gt(0) & severity.le(-.75)).rename("market")
    official = calendar.groupby("us_date").kind.agg("+".join).rename("types")
    session = pd.concat([severity, down], axis=1).join(official)
    session["calendar"] = session.types.notna()
    session["news"] = session.market & session.calendar
    session["close_known_at"] = (session.index + pd.Timedelta(hours=23, minutes=59, seconds=59)).tz_localize(
        "America/New_York").tz_convert("UTC")
    signal_times = (dates + pd.Timedelta(hours=15)).tz_localize("Asia/Shanghai").tz_convert("UTC")
    at = signal_times.searchsorted(session.close_known_at, side="right")
    mapped = session.iloc[np.flatnonzero(at < len(dates))].copy()
    selected = at[at < len(dates)]
    mapped["signal_date"] = dates[selected]
    mapped["signal_time"] = signal_times[selected]
    mapped["age"] = (pd.DatetimeIndex(mapped.signal_date)-mapped.index).days
    use = mapped.loc[mapped.age.between(1, 4)].copy()
    assert use.close_known_at.lt(use.signal_time).all()
    flags = use.groupby("signal_date")[["calendar", "market", "news"]].any()
    return flags.reindex(dates, fill_value=False), mapped


def plan(raw, states, rule):
    if rule.overlay == "original":
        return raw
    daily = raw.ffill().fillna(0)
    equities = ~daily.columns.str.startswith(("511", "551", "518"))
    risk_off = states[rule.overlay].rolling(rule.hold, min_periods=1).max().astype(bool).loc[raw.index]
    switch = risk_off.ne(risk_off.shift(fill_value=False)) & daily.loc[:, equities].gt(0).any(axis=1)
    daily.loc[risk_off, equities] *= .55
    return daily.where(raw.notna().any(axis=1) | switch, axis=0)


def check_clock(prices, calendar, dates, flags):
    last = dates[-26]
    earlier, _ = news_states(prices.loc[:last], calendar.loc[calendar.us_date.le(last)], dates[:-25])
    pd.testing.assert_frame_equal(flags.iloc[:-25], earlier)
    return earlier


def train():
    bars, events, _ = inputs("train")
    calendar, prices = load("train"), us_closes("train")
    assert calendar.us_date.dt.strftime("%Y-%m-%d").le(TRAIN_END).all()
    assert calendar.us_date.isin(prices.index).all()
    flags, timeline = news_states(prices, calendar, bars.index)
    check_clock(prices, calendar, bars.index, flags)
    timeline.to_csv(OUT / "training_news_availability.csv")
    flags.to_csv(OUT / "training_local_event_days.csv")
    signals, corr, vol = model(bars, events)
    prefix(bars, events, signals, corr, vol, 25)
    rows = []
    for signal, slots, (fold, span) in itertools.product(SIGNALS, (1, 2), FOLDS.items()):
        dates = bars.loc[slice(*span)].index
        base = Rule(signal, slots, "original", 0)
        for phase in base.entry.phases:
            raw = schedule(signals[signal], corr, vol, dates, base.entry, phase)
            for overlay, hold in CONFIGS:
                rule = Rule(signal, slots, overlay, hold)
                weights = plan(raw, flags, rule)
                for case in CASES:
                    book, *_ = replay(bars, events, weights, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(rows)
    keys = ["signal", "slots", "fold", "phase", "case"]
    fields = list(Rule.__annotations__)
    metrics = ["net_return", "max_drawdown"]
    original = data.loc[data.overlay.eq("original"), [*keys, *metrics]]
    compared = data.merge(original, on=keys, validate="many_to_one", suffixes=("", "_control"))
    compared["net_edge"] = compared.net_return - compared.net_return_control
    compared["quality_edge"] = compared.net_edge + compared.max_drawdown - compared.max_drawdown_control
    by_fold = compared.groupby([*fields, "fold"]).quality_edge.median()
    details = compared.pivot(index=[*keys, "hold"], columns="overlay", values="quality_edge")
    news_gain = (details.news - details[["calendar", "market"]].max(axis=1))
    specific = news_gain.dropna().groupby(level=["signal", "slots", "hold"]).median().rename("news_edge")
    rank = compared.groupby(fields).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"))
    rank["positive_folds"] = by_fold.gt(0).groupby(level=fields).sum()
    rank = rank.reset_index().merge(specific, on=["signal", "slots", "hold"], how="left", validate="many_to_one")
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05) &
                              rank.quality_edge.gt(0) & rank.positive_folds.ge(2) &
                              (rank.overlay.ne("news") | rank.news_edge.gt(0)))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    compared.to_csv(OUT/"training_runs.csv", index=False)
    by_fold.to_csv(OUT/"training_quality_by_fold.csv")
    proof = hashes()
    top = rank.iloc[0]
    print(rank.head(12).to_string(index=False), flush=True)
    if top.training_gate:
        rule = Rule(top.signal, int(top.slots), top.overlay, int(top.hold))
        with (OUT/"lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), asof=TRAIN_END, hashes=proof,
                           phases=rule.entry.phases, cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()),
                      stream, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=len(compared), passes=int(rank.training_gate.sum()),
                    outputs={p.name:digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["asof"] == TRAIN_END and lock["hashes"] == hashes()
    assert tuple(lock["phases"]) == Rule(**lock["rule"]).entry.phases and lock["cases"] == list(CASES)
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    train_bars, train_actions, _ = inputs("train")
    test_bars, test_actions, _ = inputs("validation")
    assert test_bars.index[-1] == pd.Timestamp(VALIDATION[1]) and list(test_bars["close"]) == lock["codes"]
    calendar = pd.concat([load("train"), load("validation")], ignore_index=True)
    prices = pd.concat([us_closes("train"), us_closes("validation")])
    assert calendar.loc[calendar.us_date.between(*VALIDATION), "us_date"].isin(prices.index).all()
    bars = pd.concat([train_bars, test_bars])
    events = {k: train_actions[k] + test_actions[k] for k in train_actions}
    flags, trace = news_states(prices, calendar, bars.index)
    earlier = check_clock(prices, calendar, bars.index, flags)
    trace.loc[trace.signal_date.isin(test_bars.index)].to_csv(OUT/"validation_event_trace.csv")
    signals, corr, vol = model(bars, events)
    short = prefix(bars, events, signals, corr, vol, 25)
    rows, audited = [], {}
    for phase in rule.entry.phases:
        full = schedule(signals[rule.signal], corr, vol, test_bars.index, rule.entry, phase)
        weights = plan(full, flags, rule)
        comparison = schedule(short[0][rule.signal], short[1], short[2], test_bars.index[:-25], rule.entry, phase)
        pd.testing.assert_frame_equal(weights.iloc[:-25], plan(comparison, earlier, rule))
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, marked, distributions, splits = replay(bars, events, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            audited[f"{phase}:{case}"] = audit(book, opened, marked, distributions, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT/f"phase{phase}_{case}_{name}.csv")
    table = pd.DataFrame(rows)
    main = table.loc[table.phase.eq(0)&table.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json",
             MARKET/"validation_bars.csv", MARKET/"validation_corporate_candidates.json",
             MARKET/"validation_new_splits.json", MARKET/"validation_official_dividends.json",
             ROOT/"validation_events_candidates.json", ROOT/"validation_verified_new_splits.json",
             OUT/"validation_release_calendar.csv", OUT/"validation_us_close.csv",
             *sorted((OUT/"raw_validation").glob("*")))
    status = dict(reaches_60=bool(main.net_return >= .60),
                  stable=bool(table.net_return.min() >= 0 and table.max_drawdown.min() >= -.15),
                  validation_sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files})
    table.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"audit.json").write_text(json.dumps(audited, indent=2), encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
