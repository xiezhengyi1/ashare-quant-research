"""Test whether peer relationships improve the ETF candidate screen."""

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_lead_lag_v16 import ARCHIVE, MARKET, ROOT, WINDOW, features, hashes as parent_hashes
from .stability_new_listings_v12 import Rule, inputs, model, replay, schedule
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "peer_entry_filter_v17"
BENCHMARK = {"active_peers": "unfiltered", "directed_links": "active_peers", "directed_positive": "active_peers"}


def hashes():
    path = Path(__file__).resolve()
    return {**parent_hashes(), path.relative_to(path.parents[2]).as_posix(): digest(path)}


def predictors(bars, events):
    directed, corr, sigma, details = features(bars, events)
    _, links, _, _ = details
    own = model(bars, events)[0]["momentum"]
    close = bars["close"]
    _, _, logret, _ = indicators(bars, events)
    returns = logret.where(close.notna())
    own_impulse = returns.rolling(3).sum() / (logret.rolling(63).std().shift(3) * np.sqrt(3))
    past_turnover = (close * bars["volume"]).rolling(20, min_periods=18).median().shift()
    lead_dates = returns.shift(2).rolling(WINDOW).count().eq(WINDOW)
    follow_dates = close.shift().rolling(WINDOW).count().eq(WINDOW)
    present = (lead_dates & follow_dates & np.isfinite(own_impulse) & past_turnover.notna()).to_numpy()
    liquidity = past_turnover.to_numpy()
    impulse = own_impulse.to_numpy()
    positive = np.zeros(close.shape, dtype=bool)
    for day in range(WINDOW + 1, len(bars)):
        idx = np.flatnonzero(present[day])
        h = corr[day-1][np.ix_(idx, idx)]
        amount = liquidity[day, idx]
        same = (h >= .65) & (h <= .94) & (amount[None, :] >= 2*amount[:, None])
        positive[day, idx] = (np.where(same, h, 0) @ impulse[day, idx]) > 0
    signals = {"unfiltered": own, "active_peers": own.where(positive),
               "directed_links": own.where(links.gt(0)), "directed_positive": directed["own_momentum"]}
    return signals, corr, sigma


def check_prefix(bars, events, fitted, n):
    last = str(bars.index[-n-1].date())
    history = {"splits": [e for e in events["splits"] if e["date"] <= last],
               "dividends": [e for e in events["dividends"] if e["ex_date"] <= last]}
    earlier = predictors(bars.iloc[:-n], history)
    for label, frame in fitted[0].items():
        pd.testing.assert_frame_equal(frame.iloc[:-n], earlier[0][label])
    np.testing.assert_array_equal(fitted[1][:-n], earlier[1])
    return earlier


def train():
    OUT.mkdir(exist_ok=True)
    bars, events, _ = inputs("train")
    fitted = predictors(bars, events)
    check_prefix(bars, events, fitted, 27)
    signals, corr, sigma = fitted
    rows = []
    for settings in itertools.product(signals, (8, 16), (1, 2), (.25, .40)):
        rule = Rule(*settings)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                target = schedule(signals[rule.signal], corr, sigma, dates, rule, phase)
                for case in CASES:
                    book, *_ = replay(bars, events, target, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    keys = [*fields[1:], "fold", "phase", "case"]
    candidates = data.loc[data.signal.isin(BENCHMARK)].assign(benchmark=lambda x: x.signal.map(BENCHMARK))
    comparables = data[["signal", *keys, "net_return", "max_drawdown", "exposure"]].rename(columns={"signal": "benchmark"})
    paired = candidates.merge(comparables, on=["benchmark", *keys], suffixes=("", "_control"), validate="many_to_one")
    paired["net_edge"] = paired.net_return - paired.net_return_control
    paired["exposure_delta"] = paired.exposure - paired.exposure_control
    paired["quality_edge"] = paired.net_edge + paired.max_drawdown - paired.max_drawdown_control
    rank = paired.groupby(fields).agg(worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"),
        exposure_delta=("exposure_delta", "median"))
    fold_edges = paired.groupby([*fields, "fold"]).quality_edge.median()
    rank["positive_folds"] = fold_edges.gt(0).groupby(level=fields).sum()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
                             rank.median_return.ge(.05) & rank.quality_edge.gt(0) & rank.positive_folds.ge(2))
    rank = rank.reset_index().sort_values(
        ["training_gate", "q25_return", "worst_drawdown", "median_return"], ascending=False, kind="stable")
    data.to_csv(OUT / "training_runs.csv", index=False)
    paired.to_csv(OUT / "training_comparison.csv", index=False)
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    print(rank.head(10).to_string(index=False), flush=True)
    best = rank.iloc[0]
    code_hashes = hashes()
    if best.training_gate:
        rule = Rule(best.signal, int(best.period), int(best.slots), float(best.risk_budget))
        with (OUT / "lock.json").open("x", encoding="utf-8") as f:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), sha256=code_hashes,
                           cutoff=TRAIN_END, locked_at=datetime.now(timezone.utc).isoformat(),
                           phases=rule.phases, cases=list(CASES)), f, indent=2)
    manifest = dict(rules=len(rank), replays=len(data), passes=int(rank.training_gate.sum()), inputs=code_hashes,
                    outputs={file.name: digest(file) for file in sorted(OUT.glob("training_*.csv"))})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def validate():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    rule = Rule(**lock["rule"])
    assert lock["cutoff"] == TRAIN_END and lock["sha256"] == hashes()
    assert tuple(lock["phases"]) == rule.phases and lock["cases"] == list(CASES)
    old, old_events, _ = inputs("train")
    new, new_events, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    bars, events = pd.concat([old, new]), {k: old_events[k] + new_events[k] for k in old_events}
    fitted = predictors(bars, events)
    earlier = check_prefix(bars, events, fitted, 21)
    ranks, corr, sigma = fitted
    rows, checks = [], {}
    for phase in rule.phases:
        planned = schedule(ranks[rule.signal], corr, sigma, new.index, rule, phase)
        pd.testing.assert_frame_equal(planned.iloc[:-21],
            schedule(earlier[0][rule.signal], earlier[1], earlier[2], new.index[:-21], rule, phase))
        planned.to_csv(OUT / f"phase{phase}_targets.csv")
        for case in CASES:
            fitted, opened, marked, cash, splits = replay(bars, events, planned, case)
            rows.append(dict(phase=phase, case=case, **stats(fitted)))
            checks[f"{phase}:{case}"] = audit(fitted, opened, marked, cash, splits, CASES[case][0])
            for table in ("daily", "trades", "positions", "dividends"):
                fitted[table].to_csv(OUT / f"phase{phase}_{case}_{table}.csv")
    output = pd.DataFrame(rows)
    main = output.loc[output.phase.eq(0) & output.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(output.net_return.min() >= 0 and output.max_drawdown.min() >= -.15),
                validation_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    output.to_csv(OUT / "validation_2026.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT / "validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(output.to_string(index=False))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
