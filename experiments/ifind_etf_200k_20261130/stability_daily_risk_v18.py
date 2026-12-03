"""Evaluate daily risk timing without changing the ETF entry signal."""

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
from .stability_broad_data import MIN_NOTIONAL
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, replay, schedule
from .stability_peer_filter_v17 import ARCHIVE, MARKET, ROOT, hashes as parent_hashes, predictors
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "daily_risk_switch_v18"
FAMILIES = ("fixed", "breadth", "portfolio_stress")
PERIODS = (8, 16)
SLOTS = (1, 2)
SCALES = (.50, .70)


@dataclass(frozen=True)
class Rule:
    overlay: str
    period: int
    slots: int
    scale: float

    @property
    def entry(self):
        return Entry("active_peers", self.period, self.slots, .25)


def hashes():
    f = Path(__file__).resolve()
    return {**parent_hashes(), f.relative_to(f.parents[2]).as_posix(): digest(f)}


def regime(enter, recover):
    change = pd.Series(np.nan, index=enter.index)
    change.loc[enter] = 1.
    change.loc[recover & recover.shift(fill_value=False)] = 0.
    return change.ffill().fillna(0).astype(bool)


def context(bars, events):
    signals, corr, sigma = predictors(bars, events)
    _, _, returns, _ = indicators(bars, events)
    close = bars["close"]
    equities = ~close.columns.str.startswith(("511", "551", "518", "15998"))
    risky = ~close.columns.str.startswith(("511", "551", "518"))
    liquid = (close * bars["volume"]).rolling(20, min_periods=18).median().ge(MIN_NOTIONAL)
    advance = returns.rolling(5).sum().where(close.notna() & liquid)
    participation = pd.Series(np.nan, index=close.index)
    for i, values in enumerate(advance.to_numpy()):
        use = np.flatnonzero(equities & np.isfinite(values) & np.isfinite(np.diag(corr[i])))
        if len(use):
            degree = (corr[i][np.ix_(use, use)] >= .75).sum(axis=1)
            participation.iloc[i] = np.average(values[use] > 0, weights=1 / degree)
    smooth = participation.rolling(3).median()
    breadth = regime(smooth.lt(.40), smooth.ge(.55))
    return signals["active_peers"], corr, sigma, returns, risky, breadth, smooth


def stress(prior_plans, returns, risky):
    measured = np.full((len(prior_plans), 2), np.nan)
    history = returns.to_numpy()
    days = returns.index.get_indexer(prior_plans.index)
    for n, day in enumerate(days):
        row = prior_plans.iloc[n].to_numpy()
        use = risky & (row > 0)
        if not use.any():
            continue
        basket = history[day-72:day+1, use] @ (row[use] / row[use].sum())
        long_vol = np.std(basket[:-10], ddof=1)
        if long_vol > 0:
            measured[n] = (basket[-5:].sum() / (long_vol * np.sqrt(5)),
                           np.std(basket[-10:], ddof=1) / long_vol)
    data = pd.DataFrame(measured, index=prior_plans.index, columns=["z5", "vol_ratio"])
    state = regime(data.z5.le(-1) & data.vol_ratio.ge(1.15), data.z5.ge(0))
    return state, data


def planning(info, dates, period, slots, phase):
    scores, corr, sigma, returns, risky, breadth, _ = info
    base = schedule(scores, corr, sigma, dates, Entry("active_peers", period, slots, .25), phase)
    daily = base.ffill().fillna(0)
    state, measures = stress(daily.shift(fill_value=0), returns, risky)
    return base, daily, risky, {"breadth": breadth.loc[dates], "portfolio_stress": state}, measures


def apply_overlay(prepared, overlay, scale):
    base, daily, risky, switches, _ = prepared
    if overlay == "original":
        return base
    if overlay == "fixed":
        fixed = base.copy()
        fixed.loc[:, risky] *= scale
        return fixed
    state = switches[overlay]
    schedule_or_switch = base.notna().any(axis=1) | (state.ne(state.shift(fill_value=False)) &
                                                   daily.loc[:, risky].gt(0).any(axis=1))
    weights = daily.copy()
    weights.loc[state, risky] *= scale
    return weights.where(schedule_or_switch, axis=0)


def check_prefix(bars, events, info, n):
    last = str(bars.index[-n-1].date())
    prefix = {"splits": [e for e in events["splits"] if e["date"] <= last],
              "dividends": [e for e in events["dividends"] if e["ex_date"] <= last]}
    earlier = context(bars.iloc[:-n], prefix)
    for i in (0, 2, 3):
        pd.testing.assert_frame_equal(info[i].iloc[:-n], earlier[i])
    np.testing.assert_array_equal(info[1][:-n], earlier[1])
    np.testing.assert_array_equal(info[4], earlier[4])
    for i in (5, 6):
        pd.testing.assert_series_equal(info[i].iloc[:-n], earlier[i])
    return earlier


def train():
    OUT.mkdir(exist_ok=True)
    bars, events, _ = inputs("train")
    info = context(bars, events)
    check_prefix(bars, events, info, 23)
    rows, diagnostics = [], []
    configs = [("original", 1.), *itertools.product(FAMILIES, SCALES)]
    for period, slots, (fold, span) in itertools.product(PERIODS, SLOTS, FOLDS.items()):
        dates = bars.loc[slice(*span)].index
        for phase in Entry("active_peers", period, slots, .25).phases:
            plan = planning(info, dates, period, slots, phase)
            base, daily, risky, state, _ = plan
            equity = daily.loc[:, risky].sum(axis=1).gt(0)
            for tag in state:
                use = state[tag] & equity
                diagnostics.append(dict(overlay=tag, period=period, slots=slots, fold=fold, phase=phase,
                                        ordered=int((use.ne(use.shift(fill_value=False))).sum()),
                                        cut_days=int(use.sum()), equity_days=int(equity.sum())))
            for overlay, scale in configs:
                weights = apply_overlay(plan, overlay, scale)
                for case in CASES:
                    book, *_ = replay(bars, events, weights, case)
                    rows.append(dict(**asdict(Rule(overlay, period, slots, scale)),
                                     fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(rows)
    keys = ["period", "slots", "fold", "phase", "case"]
    fields = list(Rule.__annotations__)
    metrics = ["net_return", "max_drawdown", "exposure"]
    original = data.loc[data.overlay.eq("original"), [*keys, *metrics]]
    fixed = data.loc[data.overlay.eq("fixed"), [*keys, "scale", *metrics]]
    paired = data.loc[~data.overlay.eq("original")].merge(original, on=keys,
        validate="many_to_one", suffixes=("", "_original")).merge(fixed, on=[*keys, "scale"],
        validate="many_to_one", suffixes=("", "_fixed"))
    for control in ("original", "fixed"):
        paired[f"net_vs_{control}"] = paired.net_return - paired[f"net_return_{control}"]
        paired[f"quality_vs_{control}"] = paired[f"net_vs_{control}"] + paired.max_drawdown - paired[f"max_drawdown_{control}"]
    rank = paired.groupby(fields).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        median_exposure=("exposure", "median"), net_edge=("net_vs_original", "median"),
        quality_original=("quality_vs_original", "median"), quality_fixed=("quality_vs_fixed", "median"))
    improvement = paired.groupby([*fields, "fold"]).quality_vs_original.median()
    rank["positive_folds"] = improvement.gt(0).groupby(level=fields).sum()
    rank = rank.reset_index()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
        rank.median_return.ge(.05) & rank.quality_original.gt(0) & rank.positive_folds.ge(2) &
        (rank.overlay.eq("fixed") | rank.quality_fixed.gt(0)))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    data.to_csv(OUT / "training_runs.csv", index=False)
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    paired.to_csv(OUT / "training_pairs.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "training_switches.csv", index=False)
    print(rank.head(12).to_string(index=False), flush=True)
    top = rank.iloc[0]
    sources = hashes()
    if top.training_gate:
        rule = Rule(top.overlay, int(top.period), int(top.slots), float(top.scale))
        with (OUT / "lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), sha256=sources, training_end=TRAIN_END,
                           phases=rule.entry.phases, cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()),
                      stream, indent=2)
    manifest = dict(inputs=sources, replay_count=len(data), candidate_count=len(rank),
                    outputs={p.name: digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"] == TRAIN_END and lock["sha256"] == hashes()
    assert lock["cases"] == list(CASES) and tuple(lock["phases"]) == Rule(**lock["rule"]).entry.phases
    return lock


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old, old_events, _ = inputs("train")
    new, new_events, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    bars, events = pd.concat([old, new]), {k: old_events[k] + new_events[k] for k in old_events}
    info = context(bars, events)
    earlier = check_prefix(bars, events, info, 23)
    rows, checks = [], {}
    for phase in rule.entry.phases:
        plan = planning(info, new.index, rule.period, rule.slots, phase)
        weights = apply_overlay(plan, rule.overlay, rule.scale)
        earlier_plan = planning(earlier, new.index[:-23], rule.period, rule.slots, phase)
        pd.testing.assert_frame_equal(weights.iloc[:-23], apply_overlay(earlier_plan, rule.overlay, rule.scale))
        weights.to_csv(OUT / f"phase{phase}_targets.csv")
        pd.concat([*plan[3].values(), plan[4]], keys=[*plan[3].keys(), "measures"], axis=1).to_csv(
            OUT / f"phase{phase}_market_state.csv")
        for case in CASES:
            book, opened, marked, cash, splits = replay(bars, events, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            checks[f"{phase}:{case}"] = audit(book, opened, marked, cash, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT / f"phase{phase}_{case}_{name}.csv")
    data = pd.DataFrame(rows)
    main = data.loc[data.phase.eq(0) & data.case.eq("base")].iloc[0]
    files = (
        ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
        MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
        MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
        ROOT/"validation_verified_new_splits.json",
    )
    status = dict(reaches_60=bool(main.net_return >= .60),
                  stable=bool(data.net_return.min() >= 0 and data.max_drawdown.min() >= -.15),
                  validation_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    data.to_csv(OUT / "validation_2026.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT / "validation_gate.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[cli.parse_args().stage]()
