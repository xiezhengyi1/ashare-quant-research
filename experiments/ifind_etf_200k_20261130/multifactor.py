"""Compare fixed factor recipes and a half-year walk-forward ETF rotation."""

import json
import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .backtest import BASE, CAPITAL, DIVIDENDS, STRESS
from .collect import OUT
from .extended_data import GROUPS, HALTS, MASTER, OLD


RESULTS = OUT / "multifactor"
WEIGHTS = {"momentum": .4, "path": .2, "volume": .2, "calm": .2}
RECIPES = {
    "momentum": ("momentum",),
    "momentum_volume": ("momentum", "volume"),
    "four_factors": tuple(WEIGHTS),
    "without_path": ("momentum", "volume", "calm"),
    "without_volume": ("momentum", "path", "calm"),
    "without_calm": ("momentum", "path", "volume"),
}
WINDOWS = {
    "2024H2": ("2024-07-01", "2024-12-31"),
    "2025H1": ("2025-01-01", "2025-06-30"),
    "2025H2": ("2025-07-01", "2025-12-31"),
    "2026H1": ("2026-01-01", "2026-06-30"),
    "2026H2": ("2026-07-01", "2026-11-30"),
}
EVALUATION = ("2025-01-01", "2026-11-30")


def distributions():
    verified = json.loads(DIVIDENDS.read_text(encoding="utf-8"))
    candidates = json.loads((OLD / "distribution_candidates.json").read_text(encoding="utf-8"))
    pending = next(event for record in candidates if record["code"] == "SH511010"
                   for event in record["dividends"] if event["ex_date"] == "2026-09-18")
    events = [CashDistribution(f"{r['code'][2:]}.{r['code'][:2]}", r["record_date"],
                               r["ex_date"], r["payment_date"], r["per_share"]) for r in verified]
    return events, CashDistribution("511010.SH", **pending)


def factor_inputs(close, volume, events):
    dividend = close * 0
    for event in events:
        dividend.loc[event.ex_date, event.code] = event.per_share
    log_move = np.log((close + dividend) / close.shift())
    total = np.exp(log_move.fillna(0).cumsum())
    sd20 = log_move.rolling(20).std()
    sd60 = log_move.rolling(60).std()
    relative_volume = np.log(volume / volume.shift().rolling(20, min_periods=19).median()).clip(-1.5, 1.5)
    path_length = log_move.abs().rolling(20).sum()
    factors = {
        "momentum": np.tanh(.6 * log_move.rolling(20).sum() / (np.sqrt(20) * sd20)
                            + .4 * log_move.rolling(60).sum() / (np.sqrt(60) * sd60)),
        "path": log_move.rolling(20).sum() / path_length,
        "volume": np.tanh(3 * (np.sign(log_move) * relative_volume).rolling(20, min_periods=19).mean()),
        "calm": -np.tanh(2 * np.log(sd20 / sd20.shift().rolling(60).median())),
    }
    assert all(x.loc["2024-07-01":].notna().all().all() for x in factors.values())
    eligible = (total > total.rolling(60).mean()) & (total.pct_change(60) > 0) & volume.notna()
    scores = {name: (sum(factors[key] * WEIGHTS[key] for key in recipe)
                     / sum(WEIGHTS[key] for key in recipe)).where(eligible)
              for name, recipe in RECIPES.items()}
    move5 = total.pct_change(5)
    scores["pullback"] = (-move5).where((total > total.rolling(60).mean()) & (move5 < 0) & volume.notna())
    return scores, factors, total


def targets(scores, dates, phase, step):
    weights = pd.DataFrame(np.nan, index=dates, columns=scores.columns)
    for day in dates[phase::step]:
        ranks = scores.loc[day].dropna().sort_values(ascending=False, kind="stable")
        chosen = {}
        for code in ranks.index:
            chosen.setdefault(GROUPS[code], code)
            if len(chosen) == 2:
                break
        weights.loc[day] = 0.
        weights.loc[day, list(chosen.values())] = .45
    return weights


def stats(fitted, opening=CAPITAL):
    daily, trades = fitted["daily"], fitted["trades"]
    nav = daily.nav
    drawdown = nav.div(nav.cummax().clip(lower=opening)).sub(1)
    return dict(nav=nav.iloc[-1], net_return=nav.iloc[-1] / opening - 1,
                max_drawdown=drawdown.min(), exposure=daily.exposure.mean(),
                orders=len(trades), costs=trades.fee.sum())


def main():
    RESULTS.mkdir(exist_ok=True)
    bars = pd.read_csv(MASTER, dtype={"date": str})
    bars.date = pd.to_datetime(bars.date, format="%Y%m%d")
    panel = bars.pivot(index="date", columns="code", values=["open", "close", "volume"])
    assert set(panel["close"].columns) == set(GROUPS)
    opens, close, volume = (panel[field] for field in ("open", "close", "volume"))
    missing = {(day.strftime("%Y%m%d"), code) for day, row in opens.isna().iterrows()
               for code in row.index[row]}
    assert missing == HALTS and opens.isna().equals(close.isna()) and opens.isna().equals(volume.isna())
    limit = close * 0 + .10
    limit[["159915.SZ", "588000.SH"]] = .20
    confirmed, pending = distributions()
    events = confirmed + [pending]
    scores, factors, total = factor_inputs(close.ffill(), volume, events)
    dates = close.loc[slice(*EVALUATION)].index
    assert all(f.index.equals(close.index) for f in factors.values())
    # This diagnostic predicts relative 10-day performance beginning tomorrow close.
    next_return_rank = (total.shift(-11) / total.shift(-1) - 1).rank(axis=1)
    signal_dates = dates[::10]
    diagnostics = []
    for label, signal in factors.items():
        ic = signal.rank(axis=1).corrwith(next_return_rank, axis=1).loc[signal_dates].dropna()
        diagnostics.append(dict(factor=label, observations=len(ic), mean_rank_ic=ic.mean(),
                                positive_fraction=(ic > 0).mean()))
    pd.DataFrame(diagnostics).to_csv(RESULTS / "factor_rank_ic.csv", index=False)

    def run(weights, cost=BASE, lag=1, distributions=events):
        idx = weights.index
        local = [event for event in distributions if idx[0] <= pd.Timestamp(event.record_date) <= idx[-1]]
        result = run_funds(opens.loc[idx], close.loc[idx], volume.loc[idx], weights, limit.loc[idx],
                           local, FundConfig(cost, initial_cash=CAPITAL, lag=lag, max_weight=1.,
                                             gross_limit=1., half_drawdown=2., exit_drawdown=2.))
        daily, trades = result["daily"], result["trades"]
        assert (daily.cash >= 0).all() and (trades.shares % 100 == 0).all()
        assert abs(daily.cash.iloc[-1] - CAPITAL - trades.cash_change.sum() - daily.dividend_cash.sum()) < 1e-6
        return result

    recipes = [(recipe, step) for recipe in RECIPES for step in (5, 10)] + [("pullback", 5)]
    spans = list(WINDOWS.items())
    training = []
    for period, span in spans[:-1]:
        idx = close.loc[slice(*span)].index
        for recipe, step in recipes:
            weights = targets(scores[recipe], idx, 0, step)
            s = [stats(run(weights, cost)) for cost in (BASE, STRESS)]
            objective = min(x["net_return"] + x["max_drawdown"] for x in s)
            training.append(dict(period=period, recipe=recipe, step=step, score=objective))
    training = pd.DataFrame(training)
    training.to_csv(RESULTS / "training.csv", index=False)

    def walk_forward(inputs):
        blocks, choices = [], []
        for i, (period, span) in enumerate(spans[1:], 1):
            previous = [name for name, _ in spans[:i]]
            summary = training[training.period.isin(previous)].groupby(["recipe", "step"]).score.agg(["min", "mean"])
            recipe, step = summary.sort_values(["min", "mean"], ascending=False).index[0]
            idx = close.loc[slice(*span)].index
            blocks.append(targets(inputs[recipe], idx, 0, step))
            choices.append(dict(period=period, recipe=recipe, step=step, selection_windows="/".join(previous)))
        return pd.concat(blocks), pd.DataFrame(choices)

    rows, subperiods = [], []

    def report(name, scenario, weights, cost=BASE, lag=1, dividends=events, keep=False):
        fitted = run(weights, cost, lag, dividends)
        rows.append(dict(strategy=name, scenario=scenario, **stats(fitted)))
        if scenario == "base":
            daily = fitted["daily"]
            for period, (start, end) in spans[1:]:
                idx = daily.loc[start:end].index
                previous = daily.loc[daily.index < idx[0], "nav"]
                opening = CAPITAL if previous.empty else previous.iloc[-1]
                trades = fitted["trades"].query("@start <= date <= @end")
                subperiods.append(dict(strategy=name, period=period,
                                       **stats({"daily": daily.loc[idx], "trades": trades}, opening)))
        if keep:
            for key in ("daily", "trades", "positions"):
                fitted[key].to_csv(RESULTS / f"{name}_{key}.csv")
            weights.to_csv(RESULTS / f"{name}_targets.csv")
            shares = fitted["positions"]
            values = shares.mul(close.ffill().loc[shares.index])
            trades = fitted["trades"]
            cash_flows = trades.groupby("code").cash_change.sum().reindex(values.columns, fill_value=0)
            accrued = fitted["dividends"].query("kind == 'accrue'").groupby("code").amount.sum()
            equity = fitted["daily"].nav.set_axis(shares.index)
            attribution = pd.DataFrame({"mean_weight": values.div(equity, axis=0).mean(),
                                        "profit": values.iloc[-1] + cash_flows + accrued.reindex(values.columns, fill_value=0)})
            assert abs(attribution.profit.sum() - (equity.iloc[-1] - CAPITAL)) < 1e-6
            attribution.to_csv(RESULTS / f"{name}_attribution.csv")

    for recipe, step in [("pullback", 5), *((name, 10) for name in RECIPES)]:
        weights = targets(scores[recipe], dates, 0, step)
        prefix, _, _ = factor_inputs(close.iloc[:-10].ffill(), volume.iloc[:-10], events)
        pd.testing.assert_frame_equal(weights.iloc[:-10], targets(prefix[recipe], dates[:-10], 0, step))
        report(recipe, "base", weights, keep=recipe in ("momentum", "four_factors", "without_volume"))
        report(recipe, "stress", weights, STRESS)
        if recipe != "pullback":
            for phase in (2, 4, 6, 8):
                schedule = targets(scores[recipe], dates, phase, step)
                report(recipe, f"phase_{phase}", schedule)
                if recipe == "without_volume":
                    report(recipe, f"stress_phase_{phase}", schedule, STRESS)

    weights, choices = walk_forward(scores)
    pd.testing.assert_index_equal(weights.index, dates)
    choices.to_csv(RESULTS / "walk_forward_choices.csv", index=False)
    report("walk_forward", "base", weights, keep=True)
    report("walk_forward", "stress", weights, STRESS)
    for recipe, schedule in (("four_factors", targets(scores["four_factors"], dates, 0, 10)),
                             ("momentum", targets(scores["momentum"], dates, 0, 10)),
                             ("without_volume", targets(scores["without_volume"], dates, 0, 10)),
                             ("walk_forward", weights)):
        report(recipe, "delay", schedule, lag=2)
    no_pending_scores, _, _ = factor_inputs(close.ffill(), volume, confirmed)
    for recipe, schedule in (("four_factors", targets(no_pending_scores["four_factors"], dates, 0, 10)),
                             ("without_volume", targets(no_pending_scores["without_volume"], dates, 0, 10)),
                             ("walk_forward", walk_forward(no_pending_scores)[0])):
        report(recipe, "without_pending_distribution", schedule, dividends=confirmed)
    for code in ("518880.SH", "511010.SH"):
        subset = scores["without_volume"].copy()
        subset.loc[:, code] = np.nan
        report("without_volume", f"exclude_{code}", targets(subset, dates, 0, 10))

    group_sizes = pd.Series(GROUPS).value_counts()
    for allocation in (.25, .90):
        baseline = pd.DataFrame(np.nan, index=dates, columns=close.columns)
        baseline.loc[dates[0]] = [allocation / len(group_sizes) / group_sizes[GROUPS[code]]
                                  for code in close.columns]
        report(f"group_buy_hold_{int(allocation * 100)}", "base", baseline, keep=True)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "results.csv", index=False)
    pd.DataFrame(subperiods).to_csv(RESULTS / "half_year_results.csv", index=False)
    print(results[results.scenario.isin(["base", "stress", "delay"])].to_string(index=False))
    print(choices.to_string(index=False))


if __name__ == "__main__":
    main()
