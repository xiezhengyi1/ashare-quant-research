"""ETF sector rotation using only the project's physically truncated training archives."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from experiments.ifind_etf_200k_20261130.stability_broad_data import OUT, corporate
from experiments.ifind_etf_200k_20261130.stability_sector_map import BENCHMARKS
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

FOLDS = {
    "A": ("2024-07-01", "2024-12-31"),
    "B": ("2025-01-01", "2025-06-30"),
    "C": ("2025-07-01", "2025-12-31"),
}
GROUPS = sorted([
    "domestic_chips", "domestic_tech", "domestic_finance", "domestic_health",
    "domestic_consumer", "new_energy", "industrials", "resources_equities",
])
EXCLUDED = {"bank_ah", "cross_cn_drug", "us_oil_equity"}
MODELS = ("breadth_concentration", "plain_sector_momentum")
INITIAL = 200_000


def load():
    bars = pd.read_csv(OUT / "train_bars.csv", header=[0, 1], index_col=0, parse_dates=True)
    assert bars.index.to_series().between("2024-01-02", "2025-12-31").all()
    groups = {
        group: {
            benchmark: sorted(
                code for code in bars["close"].columns
                if code[:6] in tickers.split()
                and pd.notna(bars["open"][code].iloc[0])
                and pd.notna(bars["close"][code].iloc[0])
                and bars["volume"][code].iloc[0] > 0
            )
            for benchmark, tickers in BENCHMARKS[group].items() if benchmark not in EXCLUDED
        }
        for group in GROUPS
    }
    codes = sorted({code for peers in groups.values() for members in peers.values() for code in members})
    bars = bars.loc[:, bars.columns.get_level_values(1).isin(codes)]
    opens, closes, volumes = (bars[field].reindex(columns=codes) for field in ("open", "close", "volume"))
    actions, unmatched = corporate("train", bars.index.strftime("%Y-%m-%d"))
    assert not [event for event in unmatched if event["code"] in codes]
    events = [
        CashDistribution(**{k: event[k] for k in CashDistribution.__annotations__})
        for event in actions["dividends"] if event["code"] in codes
    ]
    splits = [
        FundSplit(event["code"], event["date"], event["ratio"])
        for event in actions["splits"] if event["code"] in codes
    ]
    return opens, closes, volumes, events, splits, groups


def signal_book(data):
    _, close, volume, events, splits, groups = data
    paid = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    factor = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    for event in events:
        paid.loc[event.ex_date, event.code] += event.per_share
    for split in splits:
        factor.loc[split.effective_date, split.code] = split.ratio
    cumulative = factor.cumprod()
    last_mark = (close * cumulative).ffill() / cumulative
    returns = np.log((last_mark + paid) * factor / last_mark.shift(1))
    medium = np.expm1(returns.rolling(60).sum())
    short = np.expm1(returns.rolling(20).sum())
    turnover = (close * volume).where(volume.gt(0)).rolling(20).median()
    liquid = turnover.where(turnover.ge(20_000_000) & medium.notna())
    target = pd.DataFrame(0., index=close.index, columns=close.columns)
    diagnostics = []
    for date in close.loc["2024-07-01":].index:
        by_group = {}
        for group, benchmarks in groups.items():
            reps = []
            for members in benchmarks.values():
                ranked = liquid.loc[date, members].dropna().sort_values(ascending=False, kind="stable")
                reps.extend(ranked.index[:1])
            if reps:
                by_group[group] = reps
        scores = pd.Series({group: medium.loc[date, reps].median() for group, reps in by_group.items()})
        leaders = scores.sort_values(ascending=False, kind="stable").head(3)
        recent = pd.Series({group: short.loc[date, reps].median() for group, reps in by_group.items()})
        up = recent[recent.gt(0)]
        breadth = len(up) / len(recent) if len(recent) else 0.
        concentration = up.max() / up.sum() if len(up) else 1.
        for group in leaders.index:
            representative = medium.loc[date, sorted(by_group[group])].idxmax()
            target.loc[date, representative] = .99 / len(leaders)
        diagnostics.append(dict(date=date, groups=len(recent), breadth=breadth, concentration=concentration,
                                full_risk=breadth >= .5 and concentration <= .5))
    status = pd.DataFrame(diagnostics).set_index("date")
    scaled = target.mul(status["full_risk"].reindex(target.index, fill_value=False).map({True: 1., False: .5}), axis=0)
    return dict(zip(MODELS, (scaled, target))), status


def replay(data, weights, window, phase):
    opens, closes, volumes, events, splits, _ = data
    end = window[1]
    closes = closes.loc[:end]
    dates = closes.index
    signals = closes.loc[window[0]:].index[phase::5]
    targets = pd.DataFrame(np.nan, index=dates, columns=closes.columns)
    targets.loc[signals] = weights.loc[signals]
    days = set(dates.strftime("%Y-%m-%d"))
    limits = pd.DataFrame(.10, index=dates, columns=closes.columns)
    limits[[code for code in closes if code.startswith("588")]] = .20
    ledger = run_funds(
        opens.loc[dates], closes, volumes.loc[dates], targets,
        limits,
        [event for event in events if event.record_date in days],
        FundConfig(cost=CostModel(buy_cost=0, sell_cost=0, min_cost=5, slippage_bps=5),
                   initial_cash=INITIAL, max_weight=1., gross_limit=.99, half_drawdown=1., exit_drawdown=1.),
        [split for split in splits if split.effective_date in days],
    )
    trades = ledger["trades"]
    daily = ledger["daily"].loc[window[0]:]
    positions = ledger["positions"].loc[window[0]:]
    assert trades["shares"].mod(100).eq(0).all()
    nav = daily["nav"]
    assert nav.notna().all()
    held = positions.gt(0)
    exited = held.shift(fill_value=False) & ~held
    completed_weights = targets.shift(1).reindex(positions.index).ffill()
    exit_blocked = held & completed_weights.eq(0)
    return {
        "net_return": nav.iloc[-1] / INITIAL - 1,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "trades": len(trades),
        "total_fee": trades["fee"].sum(),
        "exit_count": exited.to_numpy().sum(),
        "exit_pending_position_days": exit_blocked.to_numpy().sum(),
        "terminal_positions": int(held.iloc[-1].sum()),
        "terminal_pending_exits": int(exit_blocked.iloc[-1].sum()),
        "cash_sessions": int((~held.any(axis=1)).sum()),
    }, nav


def main():
    data = load()
    weights, diagnostics = signal_book(data)
    rows = []
    phases = {}
    for fold, window in FOLDS.items():
        for phase in range(5):
            results = {}
            for model in MODELS:
                results[model], nav = replay(data, weights[model], window, phase)
                if phase == 0:
                    phases[fold, model] = nav
            control = results[MODELS[1]]["net_return"]
            rows.extend(dict(model=model, fold=fold, phase=phase, **metrics,
                             benchmark_return=control, excess_return=metrics["net_return"] - control)
                        for model, metrics in results.items())
    pd.DataFrame(rows).to_csv(HERE / "summary.csv", index=False)
    pd.concat(phases, names=["fold", "model", "date"]).rename("nav").to_csv(HERE / "phase0_daily.csv")
    window = (FOLDS["A"][0], FOLDS["C"][1])
    continuous = {model: replay(data, weights[model], window, 0)[1] for model in MODELS}
    pd.DataFrame(continuous).to_csv(HERE / "continuous_phase0_daily.csv")
    diagnostics.to_csv(HERE / "signal_diagnostics.csv")
    groups = data[-1]
    pd.DataFrame(
        [(group, benchmark, code) for group, peers in groups.items()
         for benchmark, codes in peers.items() for code in codes],
        columns=["group", "benchmark", "code"],
    ).to_csv(HERE / "universe.csv", index=False)


if __name__ == "__main__":
    main()

