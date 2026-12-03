"""Replay a benchmark-family leadership regime on the 2024–25 archive."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import pandas as pd

from .stability import CASES, FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, Rule, inputs, replay, schedule
from .stability_order_staging_v33 import BASELINE, features, hashes, prefix, stage
from .stability_sector_map import BENCHMARKS
from .stability_trend_distribution_v30 import summarize, verify
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "leadership_v40"
BASE = Rule(BASELINE, 20, 2, .22)
HIGH = Rule(BASELINE, 20, 2, .35)
ARMS = ("base_budget", "high_budget", "concentration", "concentration_rising")
PRIMARY = ARMS[-1]
EXCLUDED_SECTORS = {"bonds", "commodities"}
EXCLUDED_FAMILIES = {"gold_spot"}
LOOKBACK = 126
WINDOW = 5
TRIM = 27
KEY = ["fold", "phase", "case"]


def family_map(columns):
    by_symbol = {code.split(".")[0]: code for code in columns}
    mapping = {by_symbol[code]: family for sector, families in BENCHMARKS.items()
               if sector not in EXCLUDED_SECTORS for family, codes in families.items()
               if family not in EXCLUDED_FAMILIES for code in codes.split()}
    return pd.Series(mapping, name="family").sort_index()


def leadership(bars, actions, mapping):
    _, _, returns, _ = indicators(bars, actions)
    quotes = bars["close"][mapping.index].gt(0) & bars["volume"][mapping.index].gt(0)
    observed = returns[mapping.index].where(quotes & quotes.shift(fill_value=False))
    family = observed.T.groupby(mapping).median().T
    required = ceil(.80 * len(family.columns))
    market = family.median(axis=1).where(family.notna().sum(axis=1).ge(required))
    residual = family.sub(market, axis=0)
    continuous_member = observed.notna().rolling(WINDOW).sum().eq(WINDOW)
    continuous_family = continuous_member.T.groupby(mapping).any().T
    strength = residual.clip(lower=0).rolling(WINDOW).sum().where(continuous_family)
    size = strength.notna().sum(axis=1)
    total = strength.sum(axis=1, min_count=required)
    share = strength.div(total.where(total.gt(0)), axis=0)
    equal_share = 1 / size.where(size.ge(required))
    hhi = ((share.pow(2).sum(axis=1, min_count=required) - equal_share) / (1 - equal_share)).clip(0., 1.)
    intensity = total / size.where(size.ge(required))
    change = hhi - hhi.shift(WINDOW)
    midpoint_hhi = hhi.shift().rolling(LOOKBACK).median()
    midpoint_intensity = intensity.shift().rolling(LOOKBACK).median()
    state = pd.DataFrame(dict(families=size, strength=intensity, hhi=hhi, hhi_change=change,
                              prior_hhi_mid=midpoint_hhi, prior_strength_mid=midpoint_intensity))
    state["observable"] = state.drop(columns="families").notna().all(axis=1)
    state["concentration"] = hhi.gt(midpoint_hhi) & intensity.gt(midpoint_intensity)
    state[PRIMARY] = state.concentration & change.gt(0)
    return state, dict(family_return=family, family_residual=residual, family_strength=strength, family_share=share)


def plans(info, state, dates, phase):
    score, corr, vol, impulse = info
    low = schedule(score, corr, vol, dates, BASE, phase)
    high = schedule(score, corr, vol, dates, HIGH, phase)
    pd.testing.assert_frame_equal(low.gt(0), high.gt(0))
    weights = {ARMS[0]: low, ARMS[1]: high}
    weights.update({arm: low.where(~state.loc[dates, arm], high, axis=0) for arm in ARMS[2:]})
    for arm, requested in weights.items():
        decision, _ = stage(requested, impulse, "split")
        assert decision.sum(axis=1).le(.95 + 1e-12).all()
        yield arm, decision


def evaluate(results, switches):
    base = results.loc[results.arm.eq(ARMS[0]), KEY + ["net_return", "max_drawdown"]]
    high = results.loc[results.arm.eq(ARMS[1]), KEY + ["net_return", "max_drawdown"]]
    paired = results.merge(base.rename(columns={"net_return": "base_return", "max_drawdown": "base_mdd"}),
                           on=KEY, validate="many_to_one")
    paired = paired.merge(high.rename(columns={"net_return": "high_return", "max_drawdown": "high_mdd"}),
                          on=KEY, validate="many_to_one")
    paired["net_vs_base"] = paired.net_return - paired.base_return
    paired["quality_vs_high"] = paired.net_return + paired.max_drawdown - paired.high_return - paired.high_mdd
    fold_quality = paired.groupby(["arm", "fold"]).quality_vs_high.median()
    stress = paired.groupby(["arm", "case"]).net_vs_base.quantile(.25).unstack()
    rank = paired.groupby("arm").agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        median_net_edge=("net_vs_base", "median"), q25_net_edge=("net_vs_base", lambda x: x.quantile(.25)),
    )
    rank["positive_quality_folds_vs_high"] = fold_quality.gt(0).groupby(level="arm").sum()
    rank["high_cost_q25_edge"] = stress["higher_cost"]
    rank["high_cost_delayed_q25_edge"] = stress["higher_cost_late_open"]
    main = switches.loc[switches.arm.eq(PRIMARY)]
    rank["primary_switch_gate"] = bool(main.on_fraction.between(.20, .80).all())
    rank["training_gate"] = ((rank.index == PRIMARY) & rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
                             rank.median_return.ge(.05) & rank.median_net_edge.gt(0) & rank.q25_net_edge.gt(0) &
                             rank.high_cost_q25_edge.ge(0) & rank.high_cost_delayed_q25_edge.ge(0) &
                             rank.positive_quality_folds_vs_high.ge(2) & rank.primary_switch_gate)
    return paired, fold_quality, rank


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    group_source = script.with_name("stability_sector_map.py")
    protocol = OUT / "protocol.md"
    evidence = {**hashes(), **{p.relative_to(script.parents[2]).as_posix(): digest(p) for p in (script, group_source, protocol)}}
    bars, actions, _ = inputs("train")
    assert bars.index[-1] == pd.Timestamp(TRAIN_END)
    info = features(bars, actions)
    early_info = prefix(bars, actions, info)
    mapping = family_map(bars["close"].columns)
    state, diagnostics = leadership(bars, actions, mapping)
    cutoff = bars.index[-TRIM-1].date().isoformat()
    early_actions = {"splits": [item for item in actions["splits"] if item["date"] <= cutoff],
                     "dividends": [item for item in actions["dividends"] if item["ex_date"] <= cutoff]}
    early, early_details = leadership(bars.iloc[:-TRIM], early_actions, mapping)
    pd.testing.assert_frame_equal(state.iloc[:-TRIM], early)
    for name, table in diagnostics.items():
        pd.testing.assert_frame_equal(table.iloc[:-TRIM], early_details[name])

    records, switches, audited = [], [], {}
    for fold, (first, last) in FOLDS.items():
        dates = bars.loc[first:last].index
        base_dates = set()
        for phase in BASE.phases:
            base_dates.update(dates[i] for offset in (phase, phase + BASE.period // 2)
                              for i in range(offset, len(dates), BASE.period) if i < len(dates) - 3)
            candidates = dict(plans(info, state, dates, phase))
            if fold == "2025H2":
                for key, past in plans(early_info, early, dates[:-TRIM], phase):
                    pd.testing.assert_frame_equal(candidates[key].iloc[:-TRIM], past)
            for arm, plan in candidates.items():
                for case in CASES:
                    ledger, *market = replay(bars, actions, plan, case)
                    records.append(dict(arm=arm, fold=fold, phase=phase, case=case, **summarize(ledger)))
                    audited[f"{arm}:{fold}:{phase}:{case}"] = verify(ledger, market, plan, case)
        sampled = state.loc[sorted(base_dates)]
        known = sampled.loc[sampled.observable]
        for arm in ARMS[2:]:
            switches.append(dict(fold=fold, arm=arm, distinct_dates=len(sampled), observable=len(known),
                                 on=int(known[arm].sum()), on_fraction=float(known[arm].mean())))
        print("completed", fold, flush=True)

    assert len(records) == len(ARMS) * len(FOLDS) * len(BASE.phases) * len(CASES)
    switch_table = pd.DataFrame(switches)
    paired, fold_quality, rank = evaluate(pd.DataFrame(records), switch_table)
    outputs = {"training_runs.csv": paired, "training_quality_by_fold.csv": fold_quality,
               "training_ranking.csv": rank, "training_switches.csv": switch_table,
               "training_daily_state.csv": state, "family_map.csv": mapping, **{
                   f"training_{name}.csv": table for name, table in diagnostics.items()}}
    for name, table in outputs.items():
        table.to_csv(OUT / name, index=not isinstance(table.index, pd.RangeIndex))
    audit_path = OUT / "training_audit.json"
    audit_path.write_text(json.dumps(audited, indent=2), encoding="utf-8")
    manifest_path = OUT / "training_manifest.json"
    manifest_path.write_text(json.dumps(dict(inputs=evidence, replays=len(records), mapped_etfs=len(mapping),
        benchmark_families=int(mapping.nunique()), initial_cash=200_000, train_end=TRAIN_END, phases=BASE.phases,
        cases=list(CASES), passed=int(rank.training_gate.sum()),
        outputs={name: digest(OUT / name) for name in (*outputs, audit_path.name)}), indent=2), encoding="utf-8")
    if rank.loc[PRIMARY, "training_gate"]:
        with (OUT / "lock.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(arm=PRIMARY, base=asdict(BASE), high=asdict(HIGH), source_inputs=evidence,
                           train_end=TRAIN_END, mapped_families=mapping.to_dict(), codes=list(bars["close"].columns),
                           training_manifest_sha256=digest(manifest_path), locked_at=datetime.now(timezone.utc).isoformat()),
                      handle, indent=2)
    print(rank.to_string(), flush=True)


if __name__ == "__main__":
    main()
