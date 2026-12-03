"""Compare Hong Kong option-implied and realized volatility overlays."""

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
from .stability_hk_option_data import OUT, load
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule, sources
from .stability_v2_data import ROOT
from .stability_v3 import indicators


SIGNALS = ("persistent_extension", "acceleration")
VARIANTS = ("realized", "implied", "premium")


@dataclass(frozen=True)
class Rule:
    signal: str
    overlay: str
    scope: str
    cut: float

    @property
    def entry(self):
        return Entry(self.signal, 16, 2, .25)


def hashes():
    file = Path(__file__).resolve()
    files = (file, file.with_name("stability_hk_option_data.py"), OUT/"train_hk_sessions.csv",
             OUT/"train_market_closures.csv", OUT/"train_excluded_vendor_rows.csv",
             *sorted((OUT/"raw_train").glob("*.json")))
    return {**sources(), **{p.relative_to(file.parents[2]).as_posix(): digest(p) for p in files}}


def measures(spot):
    cash = np.log(spot[["HSI.HK", "HSCE.HK"]]).diff()
    realized = cash.rolling(20).std() * np.sqrt(252)
    implied = spot[["VHSI.HK", "VHSCEI.HK"]].set_axis(cash.columns, axis=1) / 100
    premium = implied.pow(2) - realized.pow(2)
    states = pd.DataFrame({name: values.rolling(100, min_periods=60).rank(pct=True).mean(axis=1, skipna=False)
                           for name, values in (("realized", realized), ("implied", implied), ("premium", premium))})
    return cash, states


def exposures(bars, actions, cash):
    _, _, returns, _ = indicators(bars, actions)
    pairs = cash.reindex(returns.index)
    hsi = returns.rolling(63, min_periods=42).corr(pairs["HSI.HK"])
    index = returns.rolling(63, min_periods=42).corr(pairs["HSCE.HK"])
    # Both same-date returns are known by the following mainland session.
    return (hsi.ge(.55) | index.ge(.55)).shift(fill_value=False)


def known(hk, dates):
    left = pd.DataFrame({"signal_date": dates})
    right = hk.rename_axis("hk_date").reset_index()
    available = pd.merge_asof(left, right, left_on="signal_date", right_on="hk_date",
                              allow_exact_matches=False).set_index("signal_date").rename_axis(dates.name)
    observed = available.hk_date.notna()
    assert available.loc[observed, "hk_date"].lt(available.index[observed]).all()
    return available


def switches(measurements):
    latest = measurements[list(VARIANTS)]
    changed = pd.DataFrame(np.nan, index=latest.index, columns=latest.columns)
    changed = changed.mask(latest.ge(.78), 1.).mask(latest.le(.60), 0.)
    return changed.ffill().fillna(0).astype(bool)


def plan(raw, regime, sensitivity, rule):
    if rule.overlay == "original":
        return raw
    live = raw.ffill().fillna(0)
    selection = ~raw.columns.str.startswith(("511", "551", "518"))
    affected = live.gt(0) & selection
    if rule.scope == "hk":
        affected &= sensitivity.loc[raw.index]
    active = affected.mul(regime.loc[raw.index, rule.overlay], axis=0)
    change = active.ne(active.shift(fill_value=False)).any(axis=1)
    scaled = live.mask(active, live*rule.cut)
    return scaled.where(raw.notna().any(axis=1) | change, axis=0)


def precheck(bars, actions, spot, aligned):
    last = bars.index[-28]
    earlier = known(measures(spot.loc[:last])[1], bars.index[:-27])
    pd.testing.assert_frame_equal(aligned.iloc[:-27], earlier)
    cut = last.strftime("%Y-%m-%d")
    events = {"splits": [e for e in actions["splits"] if e["date"] <= cut],
              "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cut]}
    equity_returns = measures(spot.loc[:last])[0]
    return switches(earlier), exposures(bars.iloc[:-27], events, equity_returns)


def train():
    bars, actions, _ = inputs("train")
    hk = load("train")
    assert hk.index[-1] == pd.Timestamp(TRAIN_END)
    cash, hsi_measures = measures(hk)
    local = known(hsi_measures, bars.index)
    regimes, exposure = switches(local), exposures(bars, actions, cash)
    _, trimmed = precheck(bars, actions, hk, local)
    pd.testing.assert_frame_equal(exposure.iloc[:-27], trimmed)
    local.join(regimes.add_suffix("_stress")).to_csv(OUT/"training_volatility_trace.csv")
    scores, corr, sigma = model(bars, actions)
    prefix(bars, actions, scores, corr, sigma, 27)
    rows = []
    configs = [("original", "all", 1.), *itertools.product(VARIANTS, ("hk", "all"), (.55, .75))]
    for signal, (fold, span) in itertools.product(SIGNALS, FOLDS.items()):
        dates = bars.loc[slice(*span)].index
        entry = Rule(signal, "original", "all", 1.).entry
        for phase in entry.phases:
            baseline = schedule(scores[signal], corr, sigma, dates, entry, phase)
            for names in configs:
                rule = Rule(signal, *names)
                weights = plan(baseline, regimes, exposure, rule)
                for case in CASES:
                    book, *_ = replay(bars, actions, weights, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    keys = ["signal", "fold", "phase", "case"]
    metrics = ["net_return", "max_drawdown"]
    base = data.loc[data.overlay.eq("original"), [*keys, *metrics]]
    real = data.loc[data.overlay.eq("realized"), [*keys, "scope", "cut", *metrics]]
    paired = data.merge(base, on=keys, validate="many_to_one", suffixes=("", "_base"))
    paired = paired.merge(real, on=[*keys, "scope", "cut"], how="left", validate="many_to_one", suffixes=("", "_real"))
    for tag in ("base", "real"):
        paired[f"net_{tag}"] = paired.net_return - paired[f"net_return_{tag}"]
        paired[f"edge_{tag}"] = paired[f"net_{tag}"] + paired.max_drawdown - paired[f"max_drawdown_{tag}"]
    fold_edge = paired.groupby([*fields, "fold"]).edge_base.median()
    metrics = paired.groupby(fields).agg(worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        edge_base=("edge_base", "median"), edge_realized=("edge_real", "median"),
        net_vs_realized=("net_real", "median"))
    metrics["positive_folds"] = fold_edge.gt(0).groupby(level=fields).sum()
    rank = metrics.reset_index()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05) &
        rank.edge_base.gt(0) & rank.positive_folds.ge(2) &
        (rank.overlay.eq("realized") | rank.edge_realized.gt(0)))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    fold_edge.to_csv(OUT/"training_edges_by_fold.csv")
    proof = hashes()
    best = rank.iloc[0]
    print(rank.head(12).to_string(index=False), flush=True)
    if best.training_gate:
        rule = Rule(best.signal, best.overlay, best.scope, float(best.cut))
        with (OUT/"lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), train_end=TRAIN_END, inputs=proof,
                           phases=rule.entry.phases, cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()),
                      stream, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=len(paired), passes=int(rank.training_gate.sum()),
                    outputs={p.name: digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["train_end"] == TRAIN_END and lock["inputs"] == hashes()
    assert tuple(lock["phases"]) == Rule(**lock["rule"]).entry.phases and lock["cases"] == list(CASES)
    return lock


def validation_inputs():
    lock = read_lock()
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    overseas = load("validation")
    assert overseas.index.to_series().between(*VALIDATION).all()
    return Rule(**lock["rule"]), new.index, pd.concat([old,new]), {k:a[k]+b[k] for k in a}, pd.concat([load("train"), overseas])


def validate():
    rule, dates, bars, actions, spot = validation_inputs()
    price, corr, sigma = model(bars, actions)
    shorter = prefix(bars, actions, price, corr, sigma, 27)
    cash, states = measures(spot)
    timeline = known(states, bars.index)
    trimmed_regime, trimmed_links = precheck(bars, actions, spot, timeline)
    regimes, links = switches(timeline), exposures(bars, actions, cash)
    timeline.loc[dates].join(regimes.loc[dates].add_suffix("_stress")).to_csv(OUT/"validation_volatility_trace.csv")
    rows, checks = [], {}
    for phase in rule.entry.phases:
        base = schedule(price[rule.signal], corr, sigma, dates, rule.entry, phase)
        targets = plan(base, regimes, links, rule)
        earlier = schedule(shorter[0][rule.signal], shorter[1], shorter[2], dates[:-27], rule.entry, phase)
        pd.testing.assert_frame_equal(targets.iloc[:-27], plan(earlier, trimmed_regime, trimmed_links, rule))
        targets.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, opens, close, events, splits = replay(bars, actions, targets, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            checks[f"{phase}:{case}"] = audit(book, opens, close, events, splits, CASES[case][0])
            for table in ("daily", "trades", "positions", "dividends"):
                book[table].to_csv(OUT/f"phase{phase}_{case}_{table}.csv")
    marks = pd.DataFrame(rows)
    main = marks.loc[marks.phase.eq(0)&marks.case.eq("base")].iloc[0]
    evidence = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
                MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
                MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
                ROOT/"validation_verified_new_splits.json", OUT/"validation_hk_sessions.csv",
                OUT/"validation_market_closures.csv", *sorted((OUT/"raw_validation").glob("*.json")))
    verdict = dict(reaches_60=bool(main.net_return >= .60),
                   stable=bool(marks.net_return.min() >= 0 and marks.max_drawdown.min() >= -.15),
                   validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in evidence})
    marks.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(marks.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[cli.parse_args().stage]()
