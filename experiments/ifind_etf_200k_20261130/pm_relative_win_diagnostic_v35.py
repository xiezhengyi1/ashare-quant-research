"""Training-only coverage and matched candidate diagnostics for v35."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stability_relative_win_rate_v35 as factor_module
from .pm_factor_diagnostic_v34 import fold_prices, net_leg
from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule, inputs, model, replay, schedule, sources
from .stability_order_staging_v33 import stage
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "relative_win_diagnostic_v35"
RULE = Rule("persistent_extension", 20, 2, .22)
ARMS = ("relative", "absolute", "sign_only", "relative21", "relative63")
TESTS = (("base", 1), ("higher_cost", 1), ("higher_cost_late_open", 2))
TRIM = 27


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    factor_path = Path(factor_module.__file__).resolve()
    factor_hash = digest(factor_path)
    bars, actions, _ = inputs("train")
    bases, corr, sigma = model(bars, actions)
    price = bases["persistent_extension"]
    scores = factor_module.win_rate_scores(bars, actions, price)
    frequency, valid, median = factor_module._win_frequencies(bars, actions)
    pd.testing.assert_frame_equal(scores["baseline"], price, check_exact=True)
    for arm in ARMS:
        assert (~scores[arm].notna() | price.notna()).all().all()

    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    earlier_bars = bars.iloc[:-TRIM]
    earlier_price = model(earlier_bars, known)[0]["persistent_extension"]
    earlier = factor_module.win_rate_scores(earlier_bars, known, earlier_price)
    for arm in scores:
        pd.testing.assert_frame_equal(scores[arm].iloc[:-TRIM], earlier[arm], check_exact=True)

    _, _, log_return, _ = indicators(bars, actions)
    split = next(e for e in actions["splits"] if e["code"] == "512800.SH" and e["date"] == "2025-07-07")
    stamp, split_code = pd.Timestamp(split["date"]), split["code"]
    at = bars.index.get_loc(stamp)
    payout = sum(e["per_share"] for e in actions["dividends"] if e["code"] == split_code and e["ex_date"] == split["date"])
    expected = np.log((bars["close"].at[stamp, split_code] + payout) * split["ratio"] /
                      bars["close"].iloc[at-1][split_code])
    np.testing.assert_allclose(log_return.at[stamp, split_code], expected, atol=1e-12, rtol=0)
    assert valid.at[stamp, split_code]

    daily = pd.DataFrame(index=bars.index)
    daily.index.name = "date"
    daily["valid_returns"] = valid.sum(axis=1)
    daily["market_median"] = median
    daily["baseline_eligible"] = price.notna().sum(axis=1)
    for arm in ARMS:
        daily[f"{arm}_eligible"] = scores[arm].notna().sum(axis=1)
        daily[f"{arm}_missing_among_baseline"] = (price.notna() & scores[arm].isna()).sum(axis=1)
    for name, matrix in frequency.items():
        daily[f"{name}_frequency_available"] = matrix.notna().sum(axis=1)
    daily["fold"] = "warmup"
    for fold, bounds in FOLDS.items():
        daily.loc[slice(*bounds), "fold"] = fold
    coverage = daily.groupby("fold").agg(
        days=("baseline_eligible", "size"), market_below_10=("valid_returns", lambda x: x.lt(10).sum()),
        baseline_eligible_asset_days=("baseline_eligible", "sum"),
        relative_eligible_asset_days=("relative_eligible", "sum"),
        relative_missing_asset_days=("relative_missing_among_baseline", "sum"),
        absolute_eligible_asset_days=("absolute_eligible", "sum"),
        relative21_eligible_asset_days=("relative21_eligible", "sum"),
        relative63_eligible_asset_days=("relative63_eligible", "sum")).reset_index()

    cases, leg_rows = [], []
    fee_audit = None
    zero = price * 0
    for fold, bounds in FOLDS.items():
        dates = bars.loc[slice(*bounds)].index
        frame = bars.loc[dates]
        gross, multiplier = fold_prices(bars, actions, dates)
        for phase in RULE.phases:
            raw = schedule(price, corr, sigma, dates, RULE, phase)
            if fold == "2024H2" and phase == 0:
                staged, _ = stage(raw, zero, "split")
                book, *_ = replay(bars, actions, staged, "base")
                trades = book["trades"]
                expected_fee = 5 + trades.shares.abs() * trades.price * .0005
                np.testing.assert_allclose(trades.fee, expected_fee, atol=1e-10, rtol=0)
                first_signal = raw.dropna(how="all").index[0]
                assert trades.date.iloc[0] == dates[dates.get_loc(first_signal)+1].strftime("%Y-%m-%d")
                fee_audit = dict(trades=len(trades), first_signal=str(first_signal.date()),
                                 first_trade=trades.date.iloc[0],
                                 max_absolute_fee_error=float((trades.fee - expected_fee).abs().max()))
            for day in raw.index[raw.notna().any(axis=1)]:
                for arm in ARMS:
                    common = price.loc[day].notna() & scores[arm].loc[day].notna()
                    names = price.columns[common]
                    sample = dict(fold=fold, signal_date=day.strftime("%Y-%m-%d"), phase=phase,
                                  arm=arm, common_candidates=len(names))
                    if len(names) < RULE.slots:
                        cases.extend(dict(**sample, case=case, lag=lag, status="insufficient_candidates")
                                     for case, lag in TESTS)
                        continue
                    baseline = price.loc[day, names].sort_values(ascending=False, kind="stable").index[:RULE.slots]
                    selected = scores[arm].loc[day, names].sort_values(ascending=False, kind="stable").index[:RULE.slots]
                    sample.update(baseline_codes="|".join(baseline), arm_codes="|".join(selected),
                                  names_changed=len(set(baseline) - set(selected)))
                    for case, lag in TESTS:
                        legs = []
                        for label, codes in (("baseline", baseline), ("arm", selected)):
                            for code in codes:
                                result = net_leg(frame, gross, multiplier, day, code, lag, case)
                                legs.append((label, result))
                                leg_rows.append(dict(**sample, case=case, lag=lag, book=label, code=code, **result))
                        statuses = [item["status"] for _, item in legs]
                        status = next((s for s in statuses if s != "ok"), "ok")
                        row = dict(**sample, case=case, lag=lag, status=status)
                        if status == "ok":
                            base_net = np.mean([leg["net_return"] for label, leg in legs if label == "baseline"])
                            arm_net = np.mean([leg["net_return"] for label, leg in legs if label == "arm"])
                            row.update(baseline_net=base_net, arm_net=arm_net,
                                       net_arm_minus_baseline=arm_net-base_net,
                                       entry_date=legs[0][1]["entry_date"], exit_date=legs[0][1]["exit_date"])
                        cases.append(row)

    candidates, legs = pd.DataFrame(cases), pd.DataFrame(leg_rows)
    success = candidates.loc[candidates.status.eq("ok")]
    by_day = success.groupby(["fold", "signal_date", "arm", "case"], as_index=False).agg(
        phases=("phase", "size"), baseline_net=("baseline_net", "median"), arm_net=("arm_net", "median"),
        net_arm_minus_baseline=("net_arm_minus_baseline", "median"), names_changed=("names_changed", "median"))
    by_fold = by_day.groupby(["fold", "arm", "case"], as_index=False).agg(
        days=("signal_date", "size"), changed_days=("names_changed", lambda x: x.gt(0).sum()),
        median_net_difference=("net_arm_minus_baseline", "median"),
        mean_net_difference=("net_arm_minus_baseline", "mean"),
        positive_day_share=("net_arm_minus_baseline", lambda x: x.gt(0).mean()),
        median_baseline_net=("baseline_net", "median"), median_arm_net=("arm_net", "median"))
    matchup = by_day.loc[by_day.arm.eq("relative"), ["fold", "signal_date", "case", "baseline_net", "arm_net"]].merge(
        by_day.loc[by_day.arm.eq("absolute"), ["fold", "signal_date", "case", "baseline_net", "arm_net"]],
        on=["fold", "signal_date", "case"], suffixes=("_relative", "_absolute"), validate="one_to_one")
    np.testing.assert_allclose(matchup.baseline_net_relative, matchup.baseline_net_absolute, atol=1e-12, rtol=0)
    matchup["relative_minus_absolute"] = matchup.arm_net_relative - matchup.arm_net_absolute
    placebo = matchup.groupby(["fold", "case"], as_index=False).agg(
        days=("signal_date", "size"), median_relative_minus_absolute=("relative_minus_absolute", "median"),
        mean_relative_minus_absolute=("relative_minus_absolute", "mean"),
        positive_day_share=("relative_minus_absolute", lambda x: x.gt(0).mean()))
    exclusions = candidates.groupby(["fold", "arm", "case", "status"], as_index=False).size()
    for name, table in (("daily_coverage.csv", daily.reset_index()), ("coverage_by_fold.csv", coverage),
                        ("candidate_days.csv", candidates), ("hypothetical_legs.csv", legs),
                        ("daily_paired_returns.csv", by_day), ("by_fold.csv", by_fold),
                        ("placebo_by_day.csv", matchup), ("placebo_by_fold.csv", placebo),
                        ("exclusions.csv", exclusions)):
        table.to_csv(OUT/name, index=False)
    assert digest(factor_path) == factor_hash
    root = Path(__file__).resolve().parent
    manifest = dict(train_dates=[str(bars.index[0].date()), str(bars.index[-1].date())], train_end=TRAIN_END,
                    assets=len(price.columns), corp_actions={k: len(v) for k, v in actions.items()}, folds=FOLDS,
                    baseline_rule=dict(signal="persistent_extension", period=20, slots=2, risk_budget=.22,
                                       staging="split", phases=list(RULE.phases)),
                    signal_arms=list(scores), candidate_arms=list(ARMS),
                    prefix_check=dict(cutoff=cutoff, removed_sessions=TRIM, arms=list(scores)),
                    action_check=dict(code=split_code, date=str(stamp.date()), ratio=split["ratio"],
                                      adjusted_log_return=float(expected)), execution_fee_audit=fee_audit,
                    signal_file_sha256=factor_hash, diagnostic_file_sha256=digest(Path(__file__).resolve()),
                    diagnostic_dependencies={name:digest(root/name) for name in
                                             ("pm_factor_diagnostic_v34.py", "stability_order_staging_v33.py",
                                              "stability_interactions_v26.py")},
                    input_sha256=sources(), output_sha256={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))},
                    limitations=["Top two are selected on the same pre-outcome eligible intersection, not the actual portfolio selection.",
                                 "Legs are equal 47500-CNY assumptions and exclude order rounding, fills and split staging.",
                                 "Results are daily matched predictive diagnostics; 21/63 are sensitivity-only and overlapping horizons are dependent.",
                                 "The ETF archive is not a complete point-in-time market universe."])
    (OUT/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(coverage.to_string(index=False))
    print(by_fold.to_string(index=False))


if __name__ == "__main__":
    main()
