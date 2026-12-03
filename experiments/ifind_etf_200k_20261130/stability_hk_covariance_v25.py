"""Update the Hong Kong contribution to portfolio risk at existing rebalance dates."""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_hk_option_data import SERIES, archived, load, windows
from .stability_hk_option_v24 import ARCHIVE, MARKET, ROOT, hashes as data_hashes, known
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "hk_covariance_v25"
SHARES = {"original": 0., "realized": 0., "implied25": .25, "implied60": .60}


@dataclass(frozen=True)
class Rule:
    signal: str
    method: str
    period: int
    budget: float

    @property
    def entry(self):
        return Entry(self.signal, self.period, 2, self.budget)


def hashes():
    p = Path(__file__).resolve()
    return {**data_hashes(), p.relative_to(p.parents[2]).as_posix(): digest(p)}


def market_variance(hk):
    foreign = np.log(hk[["HSI.HK", "HSCE.HK"]]).diff()
    factor = foreign.mean(axis=1)
    past = factor.rolling(63, min_periods=50).var() * 244
    fast = factor.rolling(20).var() * 244
    first, second = (hk[name] / 100 for name in ("VHSI.HK", "VHSCEI.HK"))
    r = foreign["HSI.HK"].rolling(63, min_periods=50).corr(foreign["HSCE.HK"])
    option = (first.pow(2) + second.pow(2) + 2*r*first*second) / 4
    return factor, pd.DataFrame({"past": past, "fast": fast, "option": option})


def prepare(bars, actions, hk):
    foreign, variance = market_variance(hk)
    _, _, local, _ = indicators(bars, actions)
    paired = foreign.reindex(local.index)
    denominator = paired.rolling(63, min_periods=42).var()
    beta = local.where(bars["close"].notna()).rolling(63, min_periods=42).cov(paired).div(denominator, axis=0)
    coefficients = beta.shift().fillna(0.)
    latest = known(variance, bars.index)
    price, corr, vol = model(bars, actions)
    return price, corr, vol, latest, coefficients


def sizing(raw, info, rule):
    _, corr, vol, variance, beta = info
    output = raw.copy()
    for stamp, row in raw.dropna(how="all").iterrows():
        ids = np.flatnonzero(row.to_numpy() > 0)
        if not len(ids):
            continue
        location = vol.index.get_loc(stamp)
        weights = np.full(len(ids), .95 / (2*rule.entry.slots))
        scaled = weights * vol.iloc[location, ids].to_numpy()
        matrix = .8*corr[location][np.ix_(ids, ids)] + .2*np.eye(len(ids))
        variance_before = scaled @ matrix @ scaled
        variance_after = variance_before
        state = variance.loc[stamp]
        if rule.method != "original" and pd.notna(state.past) and state.past > 0:
            k = SHARES[rule.method]
            forecast = (1-k)*state.fast + k*state.option
            ratio = np.clip(forecast/state.past, .55, 2.)
            local_beta = weights @ beta.iloc[location, ids].to_numpy()
            factor_variance = min(.80*variance_before, local_beta**2 * state.past)
            variance_after += factor_variance * (ratio - 1)
        final = weights * min(1., rule.budget / np.sqrt(variance_after))
        output.iloc[output.index.get_loc(stamp), ids] = final
    return output


def check_prefix(bars, actions, spot, info):
    cutoff = bars.index[-28]
    iso = cutoff.strftime("%Y-%m-%d")
    actions0 = {"splits": [x for x in actions["splits"] if x["date"] <= iso],
                "dividends": [x for x in actions["dividends"] if x["ex_date"] <= iso]}
    earlier = prepare(bars.iloc[:-27], actions0, spot.loc[:cutoff])
    for signal in info[0]:
        pd.testing.assert_frame_equal(info[0][signal].iloc[:-27], earlier[0][signal])
    np.testing.assert_array_equal(info[1][:-27], earlier[1])
    for i in range(2, 5):
        pd.testing.assert_frame_equal(info[i].iloc[:-27], earlier[i])
    return earlier


def collect_validation():
    read_lock()
    folder = OUT/"raw_validation"
    folder.mkdir(parents=True, exist_ok=True)
    closures = pd.read_csv(OUT/"validation_market_closures.csv", parse_dates=["date"])
    dates = pd.bdate_range(*VALIDATION).difference(pd.DatetimeIndex(closures.date))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(archived, a, b, folder) for a, b in windows(VALIDATION)]
        raw = pd.concat([job.result() for job in jobs], ignore_index=True)
    panel = raw.pivot(index="date", columns="code", values="close").loc[:, list(SERIES)]
    verified = panel.reindex(dates).rename_axis("date")
    assert verified.notna().all().all()
    extra = panel.loc[~panel.index.isin(dates)]
    extra.to_csv(OUT/"validation_excluded_vendor_rows.csv")
    verified.to_csv(OUT/"validation_hk_sessions.csv")
    print(f"{len(verified)} HK trading dates available", flush=True)


def train():
    OUT.mkdir(exist_ok=True)
    bars, actions, _ = inputs("train")
    spot = load("train")
    info = prepare(bars, actions, spot)
    check_prefix(bars, actions, spot, info)
    scores, corr, vol, variance, _ = info
    variance.to_csv(OUT/"training_forecast_inputs.csv")
    rows = []
    for signal, period, budget, (fold, span) in itertools.product(
            ("persistent_extension", "acceleration"), (12, 20), (.22, .32), FOLDS.items()):
        dates = bars.loc[slice(*span)].index
        base = Rule(signal, "original", period, budget)
        for phase in base.entry.phases:
            raw = schedule(scores[signal], corr, vol, dates, base.entry, phase)
            pd.testing.assert_frame_equal(sizing(raw, info, base), raw, check_exact=False, atol=1e-12, rtol=1e-12)
            for method in SHARES:
                rule = Rule(signal, method, period, budget)
                target = sizing(raw, info, rule)
                for case in CASES:
                    book, *_ = replay(bars, actions, target, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(rows)
    fields = list(Rule.__annotations__)
    match = ["signal", "period", "budget", "fold", "phase", "case"]
    metrics = ["net_return", "max_drawdown"]
    paired = data
    for key in ("original", "realized"):
        reference = data.loc[data.method.eq(key), [*match, *metrics]]
        paired = paired.merge(reference, on=match, validate="many_to_one", suffixes=("", f"_{key}"))
        paired[f"net_vs_{key}"] = paired.net_return-paired[f"net_return_{key}"]
        paired[f"quality_vs_{key}"] = paired[f"net_vs_{key}"]+paired.max_drawdown-paired[f"max_drawdown_{key}"]
    folds = paired.groupby([*fields, "fold"]).quality_vs_original.median()
    rank = paired.groupby(fields).agg(worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        quality_base=("quality_vs_original", "median"), quality_real=("quality_vs_realized", "median"),
        net_vs_real=("net_vs_realized", "median"))
    rank["positive_folds"] = folds.gt(0).groupby(level=fields).sum()
    rank = rank.reset_index()
    rank["training_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05) &
        rank.quality_base.gt(0) & rank.positive_folds.ge(2) & (rank.method.eq("realized") | rank.quality_real.gt(0)))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"], ascending=False, kind="stable")
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    folds.to_csv(OUT/"training_edges_by_fold.csv")
    proof = hashes()
    print(rank.head(12).to_string(index=False), flush=True)
    best = rank.iloc[0]
    if best.training_gate:
        rule = Rule(best.signal, best.method, int(best.period), float(best.budget))
        with (OUT/"lock.json").open("x", encoding="utf-8") as f:
            json.dump(dict(rule=asdict(rule), inputs=proof, codes=list(bars["close"]), train_end=TRAIN_END,
                           phases=rule.entry.phases, cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()),
                      f, indent=2)
    manifest = dict(inputs=proof, replays=len(data), rules=len(rank), passes=int(rank.training_gate.sum()),
                    outputs={f.name:digest(f) for f in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    d = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert d["train_end"] == TRAIN_END and d["inputs"] == hashes()
    assert tuple(d["phases"]) == Rule(**d["rule"]).entry.phases and d["cases"] == list(CASES)
    return d


def validation_inputs():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert list(new["close"]) == lock["codes"] and new.index[-1] == pd.Timestamp(VALIDATION[1])
    later = pd.read_csv(OUT/"validation_hk_sessions.csv", parse_dates=["date"], index_col="date")
    assert later.index.to_series().between(*VALIDATION).all() and list(later) == list(SERIES)
    return rule, new.index, pd.concat([old,new]), {k:a[k]+b[k] for k in a}, pd.concat([load("train"),later])


def validate():
    rule, dates, bars, events, hk = validation_inputs()
    info = prepare(bars, events, hk)
    prior = check_prefix(bars, events, hk, info)
    records, checks = [], {}
    info[3].loc[dates].to_csv(OUT/"validation_forecast_inputs.csv")
    for phase in rule.entry.phases:
        raw = schedule(info[0][rule.signal], info[1], info[2], dates, rule.entry, phase)
        before = schedule(prior[0][rule.signal], prior[1], prior[2], dates[:-27], rule.entry, phase)
        weights = sizing(raw, info, rule)
        pd.testing.assert_frame_equal(weights.iloc[:-27], sizing(before, prior, rule))
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, marked, distributions, splits = replay(bars, events, weights, case)
            records.append(dict(phase=phase, case=case, **stats(book)))
            checks[f"{phase}:{case}"] = audit(book, opened, marked, distributions, splits, CASES[case][0])
            for state in ("daily", "trades", "positions", "dividends"):
                book[state].to_csv(OUT/f"phase{phase}_{case}_{state}.csv")
    result = pd.DataFrame(records)
    main = result.loc[result.phase.eq(0)&result.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json", OUT/"validation_hk_sessions.csv",
             OUT/"validation_market_closures.csv", *sorted((OUT/"raw_validation").glob("*.json")))
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(result.net_return.min() >= 0 and result.max_drawdown.min() >= -.15),
                validation_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    result.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(result.to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "collect_validation", "validate"))
    {"train":train, "collect_validation":collect_validation, "validate":validate}[cli.parse_args().stage]()
