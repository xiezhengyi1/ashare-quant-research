"""Replay staggered ETF allocations with historical IOPV filters."""

import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, run_funds

from .backtest import BASE, CAPITAL, STRESS
from .collect import OUT
from .collect_iopv import CROSS_BORDER, DEST, fetch, jobs_for, reconcile
from .extended_data import GROUPS, MASTER
from .multifactor import distributions, factor_inputs, stats, targets


OUTPUT = OUT / "iopv"
PERIODS = {
    "2025H1": ("2025-01-01", "2025-06-30"),
    "2025H2": ("2025-07-01", "2025-12-31"),
    "2026": ("2026-01-01", "2026-11-30"),
    "2026H2": ("2026-07-01", "2026-11-30"),
}


def stagger(score, dates, phase, count, rebalance="scheduled"):
    offsets = tuple((phase + width * (10 // count)) % 10 for width in range(count))
    allocations = [targets(score, dates, offset, 10) for offset in offsets]
    held = sum(w.ffill().fillna(0) for w in allocations) / count
    scheduled = pd.concat([x.notna().any(axis=1) for x in allocations], axis=1).any(axis=1)
    if rebalance == "changed":
        scheduled &= held.ne(held.shift(fill_value=0)).any(axis=1)
    return held.where(scheduled, axis=0)


def premium_rules(score, premium):
    threshold = score[CROSS_BORDER_LIST].where(premium.le(.05))
    excess = premium.sub(.02).clip(lower=0).mul(4)
    penalty = score[CROSS_BORDER_LIST] - excess
    return {name: score.assign(**{code: new[code] for code in CROSS_BORDER})
            for name, new in (("cap_5pct", threshold), ("penalize_above_2pct", penalty))}


CROSS_BORDER_LIST = list(CROSS_BORDER)


def main(training_only=False):
    bars = pd.read_csv(MASTER, dtype={"date": str})
    bars.date = pd.to_datetime(bars.date, format="%Y%m%d")
    frame = bars.pivot(index="date", columns="code", values=["open", "close", "volume"])
    opens, close, volume = (frame[field] for field in ("open", "close", "volume"))
    limits = pd.DataFrame(.10, index=close.index, columns=close.columns)
    limits[["159915.SZ", "588000.SH"]] = .20
    verified, pending = distributions()
    events = verified + [pending]
    inputs, _, _ = factor_inputs(close.ffill(), volume, events)
    base_score = inputs["without_volume"]
    end = "2025-12-31" if training_only else "2026-11-30"
    dates = close.loc["2025-01-01":end].index
    if training_only:
        quotes = reconcile([fetch(job) for job in jobs_for((2025,))], "20251231")
    else:
        quotes = pd.read_csv(DEST, dtype={"date": str})
    quotes.date = pd.to_datetime(quotes.date, format="%Y%m%d")
    premium = quotes.pivot(index="date", columns="code", values="premium").reindex(dates)
    coverage = quotes.groupby("code").premium.agg(
        observed="count", sessions="size", median="median", max_premium="max",
        above_5pct=lambda x: x.dropna().gt(.05).sum())
    if not training_only:
        coverage.to_csv(OUTPUT / "iopv_coverage.csv")
    derived = {"price": base_score.loc[dates], **premium_rules(base_score.loc[dates], premium)}
    late = premium_rules(base_score.loc[dates], premium.shift())
    results = []

    def simulate(weights, cost=BASE, lag=1, payouts=events):
        idx = weights.index
        local = [e for e in payouts if idx[0] <= pd.Timestamp(e.record_date) <= idx[-1]]
        fitted = run_funds(opens.loc[idx], close.loc[idx], volume.loc[idx], weights, limits.loc[idx], local,
                           FundConfig(cost, initial_cash=CAPITAL, lag=lag, max_weight=1.,
                                      gross_limit=1., half_drawdown=2., exit_drawdown=2.))
        daily, trades = fitted["daily"], fitted["trades"]
        assert (daily.cash >= 0).all() and (trades.shares % 100 == 0).all()
        assert abs(daily.cash.iloc[-1] - CAPITAL - trades.cash_change.sum() - daily.dividend_cash.sum()) < 1e-6
        return fitted

    def record(rule, cohorts, phase, case, fitted, rebalance="scheduled"):
        daily = fitted["daily"]
        result = {"rule": rule, "cohorts": cohorts, "rebalance": rebalance,
                  "phase": phase, "case": case, **stats(fitted)}
        for period, (start, end) in PERIODS.items():
            if training_only and period.startswith("2026"):
                continue
            section = daily.loc[start:end, "nav"]
            prev = daily.loc[daily.index < section.index[0], "nav"]
            initial = CAPITAL if prev.empty else prev.iloc[-1]
            result[f"{period}_return"] = section.iloc[-1] / initial - 1
            result[f"{period}_dd"] = (section / section.cummax().clip(lower=initial) - 1).min()
        results.append(result)

    # A single main book compares conventional portfolios at all five start phases.
    for rule, scores in derived.items():
        for cohorts, rebalance, phases in ((1, "scheduled", range(0, 10, 2)),
                                            (2, "scheduled", range(5)), (2, "changed", range(5)),
                                            (5, "scheduled", range(2)), (5, "changed", range(2))):
            for phase in phases:
                weights = stagger(scores, dates, phase, cohorts, rebalance)
                pd.testing.assert_frame_equal(weights.iloc[:-10],
                                              stagger(scores.iloc[:-10], dates[:-10], phase, cohorts, rebalance))
                assert weights.fillna(0).sum(axis=1).le(.9 + 1e-9).all()
                for case, cost in (("base", BASE), ("stress", STRESS)):
                    result = simulate(weights, cost)
                    record(rule, cohorts, phase, case, result, rebalance)
    grid = pd.DataFrame(results)
    grid["training_score"] = grid[["2025H1_return", "2025H2_return"]].add(
        grid[["2025H1_dd", "2025H2_dd"]].to_numpy()).min(axis=1)
    ranking = grid.groupby(["rule", "cohorts", "rebalance"]).training_score.agg(["median", "min"])
    ranking = ranking.sort_values(["median", "min"], ascending=False)
    if training_only:
        ranking.to_csv(OUTPUT / "training_locked.csv")
        print(ranking.to_string())
        return
    locked = pd.read_csv(OUTPUT / "training_locked.csv", index_col=[0, 1, 2])
    pd.testing.assert_frame_equal(ranking, locked)
    ranking.to_csv(OUTPUT / "training_selection.csv")
    chosen = ranking.index[0]
    group_sizes = pd.Series(GROUPS).value_counts()
    baseline = pd.DataFrame(np.nan, index=dates, columns=close.columns)
    baseline.loc[dates[0]] = [.90 / len(group_sizes) / group_sizes[GROUPS[code]] for code in close.columns]
    record("buy_hold_90", 0, 0, "base", simulate(baseline))
    verified_inputs, _, _ = factor_inputs(close.ffill(), volume, verified)
    verified_price = verified_inputs["without_volume"].loc[dates]
    verified_scores = {"price": verified_price, **premium_rules(verified_price, premium)}
    references = [(rule, 5, "changed") for rule in derived]
    for rule, cohorts, rebalance in dict.fromkeys([chosen, *references]):
        weights = stagger(derived[rule], dates, 0, cohorts, rebalance)
        result = simulate(weights)
        label = f"{rule}_{cohorts}_{rebalance}"
        for key in ("daily", "trades", "positions"):
            result[key].to_csv(OUTPUT / f"{label}_{key}.csv")
        weights.to_csv(OUTPUT / f"{label}_targets.csv")
        record(rule, cohorts, 0, "delay_open", simulate(weights, lag=2), rebalance)
        record(rule, cohorts, 0, "omit_pending_dividend", simulate(
            stagger(verified_scores[rule], dates, 0, cohorts, rebalance), payouts=verified), rebalance)
        if rule in late:
            record(rule, cohorts, 0, "iopv_lag_1",
                   simulate(stagger(late[rule], dates, 0, cohorts, rebalance)), rebalance)
    table = pd.DataFrame(results)
    table.to_csv(OUTPUT / "results.csv", index=False)
    summary = table.loc[table.case.isin(["base", "stress"])].groupby(
        ["rule", "cohorts", "rebalance", "case"]).agg(
            phases=("phase", "size"), median_return=("net_return", "median"),
            worst_return=("net_return", "min"), median_drawdown=("max_drawdown", "median"),
            worst_drawdown=("max_drawdown", "min"), median_2026=("2026_return", "median"),
            best_2026=("2026_return", "max"), worst_2026=("2026_return", "min"),
            median_2026H2=("2026H2_return", "median"), median_orders=("orders", "median"))
    summary.to_csv(OUTPUT / "robustness_summary.csv")
    print(ranking.to_string())
    print(table.loc[table.phase.eq(0), ["rule", "cohorts", "rebalance", "case", "net_return", "max_drawdown",
                                        "2026_return", "2026H2_return", "orders"]].to_string(index=False))


if __name__ == "__main__":
    main()
