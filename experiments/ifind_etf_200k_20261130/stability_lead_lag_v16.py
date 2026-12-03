"""Test trading a peer's directional impulse after the next ETF open."""

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BASE
from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_v7 import OUT as MARKET
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule, inputs, model, replay, schedule, sources
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "liquid_peer_lead_lag_v16"
FAMILIES = ("own_momentum", "peer_impulse", "peer_catch_up")
WINDOW = 84


def hashes():
    path = Path(__file__).resolve()
    return {**sources(), path.relative_to(path.parents[2]).as_posix(): digest(path)}


def cross_correlations(past_returns, later_intraday):
    x = past_returns - past_returns.mean(axis=0)
    y = later_intraday - later_intraday.mean(axis=0)
    sx = np.linalg.norm(x, axis=0)
    sy = np.linalg.norm(y, axis=0)
    corr = np.full((x.shape[1], y.shape[1]), np.nan)
    valid_x, valid_y = sx > 0, sy > 0
    corr[np.ix_(valid_x, valid_y)] = (x[:, valid_x] / sx[valid_x]).T @ (y[:, valid_y] / sy[valid_y])
    return corr


def features(bars, events):
    scores, correlations, annual_vol = model(bars, events)
    _, _, logret, opening = indicators(bars, events)
    turnover = (bars["close"] * bars["volume"]).rolling(20, min_periods=18).median().shift()
    observed_returns = logret.where(bars["close"].notna())
    own_vol = logret.rolling(63).std().shift(3)
    impulse = observed_returns.rolling(3).sum() / (own_vol * np.sqrt(3))
    raw = observed_returns.to_numpy()
    intraday = np.log(bars["close"] / bars["open"]).to_numpy()
    own = impulse.to_numpy()
    traded = turnover.to_numpy()
    shared = np.full(logret.shape, np.nan)
    links = np.zeros(logret.shape, dtype=np.int16)
    for day in range(WINDOW + 1, len(bars)):
        lead = raw[day-WINDOW-1:day-1]
        follow = intraday[day-WINDOW:day]
        present = np.isfinite(lead).all(axis=0) & np.isfinite(follow).all(axis=0)
        present &= np.isfinite(own[day]) & np.isfinite(traded[day])
        idx = np.flatnonzero(present)
        a = cross_correlations(lead[:WINDOW//2, idx], follow[:WINDOW//2, idx])
        b = cross_correlations(lead[WINDOW//2:, idx], follow[WINDOW//2:, idx])
        strength = (a.T + b.T - a - b) / 2
        historical = correlations[day-1][np.ix_(idx, idx)]
        amounts = traded[day, idx]
        good = (historical >= .65) & (historical <= .94) & (amounts[None, :] >= 2*amounts[:, None])
        good &= (a.T > 0) & (b.T > 0) & (strength >= .08)
        count = good.sum(axis=1)
        weights = np.where(good, strength, 0)
        valid = count > 0
        shared[day, idx[valid]] = (weights[valid] @ own[day, idx]) / weights[valid].sum(axis=1)
        links[day, idx] = count
    peer = pd.DataFrame(shared, index=logret.index, columns=logret.columns)
    link_count = pd.DataFrame(links, index=logret.index, columns=logret.columns)
    allowed = scores["momentum"].notna() & peer.gt(0)
    trend_rank = scores["momentum"].where(allowed).rank(axis=1, pct=True)
    peer_rank = peer.where(allowed).rank(axis=1, pct=True)
    gap_rank = (peer - impulse).where(allowed).rank(axis=1, pct=True)
    signals = {"own_momentum": trend_rank,
               "peer_impulse": .4*trend_rank + .6*peer_rank,
               "peer_catch_up": .45*trend_rank + .35*peer_rank + .20*gap_rank}
    total = np.exp(logret.fillna(0).cumsum()).where(bars["close"].notna())
    return signals, correlations, annual_vol, (peer, link_count, opening, total)


def prefix_check(bars, events, fitted, removed):
    day = str(bars.index[-removed-1].date())
    known = {"splits": [e for e in events["splits"] if e["date"] <= day],
             "dividends": [e for e in events["dividends"] if e["ex_date"] <= day]}
    earlier = features(bars.iloc[:-removed], known)
    for tag in FAMILIES:
        pd.testing.assert_frame_equal(fitted[0][tag].iloc[:-removed], earlier[0][tag])
    np.testing.assert_array_equal(fitted[1][:-removed], earlier[1])
    pd.testing.assert_frame_equal(fitted[2].iloc[:-removed], earlier[2])
    for full, short in zip(fitted[3], earlier[3]):
        pd.testing.assert_frame_equal(full.iloc[:-removed], short)
    return earlier


def prediction_check(scores, details, spans):
    peer, links, opened, close = details
    rows = []
    slip = BASE.slippage_bps / 10_000
    fee = BASE.min_cost / 47_500
    for fold, span in FOLDS.items():
        dates = spans.loc[slice(*span)].index
        for horizon in (4, 9):
            for day in dates[:-horizon-1:horizon+1]:
                i = peer.index.get_loc(day)
                available = len(scores["own_momentum"].loc[day].dropna())
                if available < 6:
                    continue
                for family, rank in scores.items():
                    names = rank.loc[day].dropna().nlargest(3).index
                    first = opened.loc[:, names].iloc[i+1]
                    final = opened.loc[:, names].iloc[i+horizon+1]
                    night = first / close.loc[day, names] - 1
                    net = (1-fee) * final / first * (1-slip) / (1+slip) - fee - 1
                    rows.append(dict(fold=fold, horizon=horizon, date=day, signal=family, available=available,
                                     observed_net=net.count(), next_gap=night.mean(), forward_net=net.mean(),
                                     average_links=links.loc[day, names].mean(), codes=" ".join(names)))
    events = pd.DataFrame(rows)
    control = events.loc[events.signal.eq("own_momentum"), ["fold", "horizon", "date", "next_gap", "forward_net"]]
    paired = events.merge(control, on=["fold", "horizon", "date"], validate="many_to_one", suffixes=("", "_control"))
    paired["open_gap_edge"] = paired.next_gap - paired.next_gap_control
    paired["net_edge"] = paired.forward_net - paired.forward_net_control
    paired.to_csv(OUT / "training_next_open_events.csv", index=False)
    result = paired.groupby(["signal", "fold", "horizon"]).agg(
        dates=("date", "size"), available=("available", "median"), average_links=("average_links", "mean"),
        overnight_edge=("open_gap_edge", "median"), net_edge=("net_edge", "median"))
    result.to_csv(OUT / "training_next_open_summary.csv")
    return result


def train():
    OUT.mkdir(exist_ok=True)
    bars, events, _ = inputs("train")
    fitted = features(bars, events)
    prefix_check(bars, events, fitted, 32)
    scores, corr, sigma, details = fitted
    prediction_check(scores, details, bars)
    rows = []
    for spec in itertools.product(FAMILIES, (8, 16), (1, 2), (.25, .40)):
        rule = Rule(*spec)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                targets = schedule(scores[rule.signal], corr, sigma, dates, rule, phase)
                for case in CASES:
                    ledger, *_ = replay(bars, events, targets, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(ledger)))
    runs = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    keys = [*fields[1:], "fold", "phase", "case"]
    base = runs.loc[runs.signal.eq("own_momentum"), [*keys, "net_return", "max_drawdown"]]
    paired = runs.merge(base, on=keys, validate="many_to_one", suffixes=("", "_control"))
    paired["net_edge"] = paired.net_return - paired.net_return_control
    paired["quality_edge"] = paired.net_edge + paired.max_drawdown - paired.max_drawdown_control
    score = paired.groupby(fields).agg(worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"))
    folds = paired.groupby([*fields, "fold"]).quality_edge.median()
    score["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    score["training_gate"] = (score.worst_return.ge(-.05) & score.worst_drawdown.ge(-.15) &
                              score.median_return.ge(.05) & score.quality_edge.gt(0) & score.positive_folds.ge(2))
    rank = score.reset_index().sort_values(
        ["training_gate", "q25_return", "worst_drawdown", "median_return"], ascending=False, kind="stable")
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    paired.to_csv(OUT / "training_runs.csv", index=False)
    folds.to_csv(OUT / "training_pair_by_fold.csv")
    best = rank.iloc[0]
    print(rank.head(12).to_string(index=False), flush=True)
    training_hashes = hashes()
    if best.training_gate:
        rule = Rule(best.signal, int(best.period), int(best.slots), float(best.risk_budget))
        with (OUT / "lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), sha256=training_hashes,
                           training_end=TRAIN_END, locked_at=datetime.now(timezone.utc).isoformat(),
                           phases=rule.phases, cases=list(CASES)), stream, indent=2)
    output_files = ("training_ranking", "training_runs", "training_pair_by_fold",
                    "training_next_open_events", "training_next_open_summary")
    manifest = dict(rules=len(rank), replays=len(paired), passes=int(rank.training_gate.sum()),
                    inputs=training_hashes, outputs={f"{f}.csv": digest(OUT / f"{f}.csv") for f in output_files})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def validate():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    rule = Rule(**lock["rule"])
    assert lock["training_end"] == TRAIN_END and lock["sha256"] == hashes()
    assert lock["cases"] == list(CASES) and tuple(lock["phases"]) == rule.phases
    train_bars, train_events, _ = inputs("train")
    new, new_events, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    bars = pd.concat([train_bars, new])
    events = {k: train_events[k] + new_events[k] for k in train_events}
    fitted = features(bars, events)
    shorter = prefix_check(bars, events, fitted, 23)
    scores, corr, sigma, _ = fitted
    dates = new.index
    rows, verified = [], {}
    for phase in rule.phases:
        weights = schedule(scores[rule.signal], corr, sigma, dates, rule, phase)
        pd.testing.assert_frame_equal(weights.iloc[:-23],
            schedule(shorter[0][rule.signal], shorter[1], shorter[2], dates[:-23], rule, phase))
        weights.to_csv(OUT / f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, close, cash, splits = replay(bars, events, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            verified[f"{phase}:{case}"] = audit(book, opened, close, cash, splits, CASES[case][0])
            for table in ("daily", "trades", "positions", "dividends"):
                book[table].to_csv(OUT / f"phase{phase}_{case}_{table}.csv")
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
    (OUT / "audit.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")
    (OUT / "validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(output.to_string(index=False))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
