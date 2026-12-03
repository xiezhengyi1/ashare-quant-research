"""Adjusted-price research screen. Its candidates require raw-price ledger replay."""

import itertools

import numpy as np
import pandas as pd

from .extended_data import MASTER
from .goal_data import ROOT
from .multifactor import distributions, factor_inputs


def data():
    market = pd.read_csv(MASTER, dtype={"date": str})
    market.date = pd.to_datetime(market.date, format="%Y%m%d")
    base = market.pivot(index="date", columns="code", values=["open", "close", "volume"])
    o, c, v = (base[field] for field in ("open", "close", "volume"))
    verified, pending = distributions()
    _, _, total = factor_inputs(c.ffill(), v, verified + [pending])
    opens = o * (total / c.ffill())
    raw = pd.read_csv(ROOT / "sector_daily.csv", parse_dates=["date"])
    raw_open = raw.loc[~raw.adjusted].pivot(index="date", columns="code", values="open")
    raw_close = raw.loc[~raw.adjusted].pivot(index="date", columns="code", values="close")
    raw_volume = raw.loc[~raw.adjusted].pivot(index="date", columns="code", values="lots") * 100
    adj_open = raw.loc[raw.adjusted].pivot(index="date", columns="code", values="open").reindex(raw_open.index)
    adj_close = raw.loc[raw.adjusted].pivot(index="date", columns="code", values="close").reindex(raw_close.index)
    assert raw_open.index.equals(o.index) and adj_open.isna().equals(adj_close.isna())
    assert not adj_open.iloc[:-1].isna().any().any()
    for symbol in adj_open.columns[adj_open.iloc[-1].isna()]:
        # Tencent's adjusted bar may publish later than its unadjusted bar.
        # Estimate the last adjusted mark with the stable affine mapping from the prior month.
        adjusted = adj_close[symbol].iloc[-21:-1]
        slope, intercept = np.polyfit(raw_close[symbol].loc[adjusted.index], adjusted, 1)
        assert (adjusted - (slope * raw_close[symbol].loc[adjusted.index] + intercept)).abs().max() < .002
        adj_close.loc[raw_close.index[-1], symbol] = slope * raw_close[symbol].iloc[-1] + intercept
        adj_open.loc[raw_open.index[-1], symbol] = slope * raw_open[symbol].iloc[-1] + intercept
    assert not adj_close.isna().any().any()
    return pd.concat([opens, adj_open], axis=1), pd.concat([total, adj_close], axis=1), pd.concat([v, raw_volume], axis=1)


def candidates(close, volume):
    moves = np.log(close).diff()
    out = {}
    for n in (5, 10, 20, 40, 60, 120):
        trend = close / close.rolling(n).mean() - 1
        impulse = close.pct_change(n)
        risk = moves.rolling(n).std()
        out[f"momentum{n}"] = impulse.where(impulse > 0)
        out[f"risk_adj{n}"] = impulse.div(risk).where(impulse > 0)
        out[f"reltrend{n}"] = trend.where(trend > 0)
    for fast, slow in ((2, 20), (3, 40), (5, 60), (10, 120)):
        short_move = close.pct_change(fast)
        trend = close > close.rolling(slow).mean()
        long_move = close.pct_change(slow)
        smooth = moves.rolling(slow).sum().div(moves.abs().rolling(slow).sum())
        trend_score = long_move.rank(axis=1, pct=True)
        pullback_score = (-short_move).rank(axis=1, pct=True)
        out[f"pullback{fast}_{slow}"] = (-short_move).where(trend & (short_move < 0))
        out[f"trendpullback{fast}_{slow}"] = (.6 * trend_score + .4 * pullback_score).where(trend)
        out[f"smooth{fast}_{slow}"] = (.6 * trend_score + .4 * smooth.rank(axis=1, pct=True)).where(trend)
        relative_volume = np.log(volume / volume.rolling(slow).median().shift()).clip(-1.5, 1.5)
        flow = (np.sign(moves) * relative_volume).rolling(fast).mean()
        out[f"pricevolume{fast}_{slow}"] = (.6 * trend_score + .4 * flow.rank(axis=1, pct=True)).where(trend)
    return out


def simulate(opens, close, arrays, steps, lags, cost_bps):
    # Continuous shares, next open, transaction cost and drift. An initial screen only.
    num_rules, _, num_etf = arrays.shape
    holdings = np.zeros((num_rules, num_etf))
    cash = np.full(num_rules, 200_000.)
    previous_open = opens[0]
    equity = []
    for day, (price, mark) in enumerate(zip(opens, close)):
        holdings *= price / previous_open
        previous_open = price
        nav = cash + holdings.sum(axis=1)
        signal_day = day - lags
        trading = (signal_day >= 0) & (signal_day % steps == 0)
        desired = arrays[np.arange(num_rules), np.maximum(signal_day, 0), :] * nav[:, None]
        change = np.where(trading[:, None], desired - holdings, 0.)
        fees = (np.where(abs(change) > 1e-7, 5., 0.) + abs(change) * cost_bps / 1e4).sum(axis=1)
        holdings += change
        cash -= change.sum(axis=1) + fees
        assert (cash >= -1e-6).all()
        equity.append(cash + (holdings * (mark / price)).sum(axis=1))
    return np.array(equity)


def main():
    opens, close, volume = data()
    scores = candidates(close, volume)
    dates = close.loc["2025":].index
    jobs = list(itertools.product(scores, (1, 2, 3), (3, 5, 10, 20)))
    weights = []
    for name, top, _ in jobs:
        score = scores[name].loc[dates].where(volume.loc[dates] > 0)
        ranks = score.rank(axis=1, ascending=False, method="first")
        weights.append((ranks <= top).to_numpy(float) * (.98 / top))
    arrays = np.stack(weights)
    # A halted ETF uses the last close for valuation. This approximation is never acceptance evidence.
    execution = opens.fillna(close.shift()).loc[dates].to_numpy()
    marks = close.loc[dates].to_numpy()
    steps = np.array([job[2] for job in jobs])
    lags = np.ones(len(jobs), dtype=int)
    year_end = dates.get_loc("2025-12-31")
    rows = []
    for cost_bps in (5, 10):
        equity = simulate(execution, marks, arrays, steps, lags, cost_bps)
        end = equity[-1] / 200_000 - 1
        year = equity[-1] / equity[year_end] - 1
        drawdown = (equity / np.maximum.accumulate(equity, axis=0) - 1).min(axis=0)
        for i, (score, top, step) in enumerate(jobs):
            rows.append(dict(score=score, top=top, step=step, slippage_bps=cost_bps,
                             cumulative=end[i], year2026=year[i], max_drawdown=drawdown[i],
                             year2025=equity[year_end, i]/200_000-1,
                             target_score=min(end[i], year[i]/.4)))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "adjusted_screen.csv", index=False)
    print(f"{len(jobs)} rules; {len(close.columns)} ETFs")
    print(result.query("slippage_bps == 5").nlargest(10, "target_score").to_string(index=False))


if __name__ == "__main__":
    main()
