"""Replay five independent cash books for each frozen training window."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from ...round5.cash_starts import (
    BASE, CONFIG, HERE as ROUND5, SESSIONS, STUDY, TRAIN, CashDistribution,
    np, pd, prepare, read_events, run_share_portfolio,
)


OUTPUT = Path(__file__).resolve().parent
MODEL = "peer_diffusion"
CAPITAL = CONFIG.initial_cash
SLEEVE = replace(CONFIG, initial_cash=CAPITAL / 5)
FIELDS = ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")


def replay_phase(phase):
    scores = pd.read_pickle(BASE / "diffusion/scores.pkl")[[MODEL]].assign(fold="window").sort_index()
    calendar = scores.index.get_level_values("datetime").unique()
    assert len(calendar) == 368 and calendar.min().year == 2024 and calendar.max().year == 2025
    market, _ = prepare(TRAIN, "2025-12-31")
    eligibility = scores[MODEL].unstack().notna().reindex_like(market["eligible"]).eq(True)
    market["eligible"] &= eligibility
    fields = [market[key] for key in FIELDS]
    events, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", market["eligible"].columns)
    events.extend([
        CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
        CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
    ])
    rows, paths = [], []
    for number, start in enumerate(calendar[:len(calendar) - SESSIONS + 1]):
        end = calendar[number + SESSIONS - 1]
        first, last = str(start.date()), str(end.date())
        result = run_share_portfolio(
            scores.loc[start:end], *fields,
            [event for event in events if first <= event.record_date <= last],
            MODEL, "window", phase=phase, config=SLEEVE,
            share_distributions=[event for event in shares if first <= event.record_date <= last],
        )
        daily, trades, metrics = result["daily"], result["trades"], result["metrics"]
        assert list(daily.index) == calendar[number:number + SESSIONS].strftime("%Y-%m-%d").tolist()
        assert daily.nav.iloc[0] == daily.cash.iloc[0] == SLEEVE.initial_cash == 40_000
        paths.append(daily[["nav", "cash", "market_value"]].reset_index().assign(start=first, end=last, phase=phase))
        rows.append(dict(
            start=first, end=last, phase=phase, terminal_nav=daily.nav.iloc[-1],
            net=metrics["net_return"], drawdown=metrics["max_drawdown"],
            fees=trades.fee.sum(), trades=len(trades), mean_exposure=metrics["mean_exposure"],
            ending_exposure=metrics["ending_exposure"], invested_sessions=daily.holdings.gt(0).sum(),
            mean_holdings=metrics["mean_holdings"],
        ))
        if (number + 1) % 25 == 0:
            print(f"Phase {phase}: {number + 1}/150", flush=True)
    return pd.DataFrame(rows), pd.concat(paths, ignore_index=True)


def metrics(frame, label):
    returns, drawdowns, fees = frame.net, frame.drawdown, frame.fees
    p10, p90 = returns.quantile([.10, .90])
    return dict(
        portfolio=label, windows=len(frame), median_net=returns.median(), worst_net=returns.min(),
        best_net=returns.max(), p10_net=p10, p90_net=p90, p90_p10=p90-p10,
        at_least_50pct=int(returns.ge(.5).sum()), median_drawdown=drawdowns.median(),
        worst_drawdown=drawdowns.min(), best_drawdown=drawdowns.max(),
        median_fees=fees.median(), mean_fees=fees.mean(), min_fees=fees.min(), max_fees=fees.max(),
    )


def main():
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(replay_phase, range(5)))
    sleeves = pd.concat([rows for rows, _ in results], ignore_index=True).sort_values(["start", "phase"])
    daily = pd.concat([paths for _, paths in results], ignore_index=True)
    keys = ["start", "end"]
    assert sleeves.groupby(keys).size().eq(5).all() and len(sleeves) == 750
    assert daily.groupby(keys + ["date"]).size().eq(5).all() and len(daily) == 150 * SESSIONS * 5
    portfolio = daily.groupby(keys + ["date"])[["nav", "cash", "market_value"]].sum().reset_index()
    portfolio["net"] = portfolio.nav / CAPITAL - 1
    peak = portfolio.groupby(keys).nav.cummax().clip(lower=CAPITAL)
    portfolio["drawdown"] = portfolio.nav / peak - 1
    portfolio["exposure"] = portfolio.market_value / portfolio.nav
    windows = portfolio.groupby(keys).agg(
        terminal_nav=("nav", "last"), net=("net", "last"), drawdown=("drawdown", "min"),
        mean_exposure=("exposure", "mean"), ending_exposure=("exposure", "last"),
    ).join(sleeves.groupby(keys)[["fees", "trades"]].sum())
    np.testing.assert_allclose(windows.terminal_nav, sleeves.groupby(keys).terminal_nav.sum())
    baseline = pd.read_csv(ROUND5 / "cash_starts_peer_diffusion.csv").set_index(keys)
    assert windows.index.equals(baseline.index) and len(windows) == 150
    pairs = windows.join(baseline[["net", "drawdown", "fees", "terminal_nav", "trades"]].add_prefix("baseline_"))
    for metric in ("net", "drawdown", "fees"):
        pairs[f"delta_{metric}"] = pairs[metric] - pairs[f"baseline_{metric}"]
    summary = pd.DataFrame([metrics(windows, "five_sleeves"), metrics(baseline, "single_phase_0")])
    sleeves.to_csv(OUTPUT / "sleeve_windows.csv", index=False)
    portfolio.to_csv(OUTPUT / "portfolio_daily.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_windows.csv")
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
