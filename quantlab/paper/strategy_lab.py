"""Six fixed causal hypotheses; parameters are registered before evaluation."""
import numpy as np


NAMES = ("breakout55", "trend50_200", "market_residual63", "downside_lowrisk60",
         "strong_pullback5", "vol_managed_trend")


def build_signals(close, market, eligible):
    returns = close.pct_change(fill_method=None)
    market_returns = market.pct_change(fill_method=None)
    vol = returns.rolling(60, min_periods=60).std()
    trend = close / close.shift(126) - 1
    market_on = market.gt(market.rolling(120, min_periods=120).mean())
    stock_on = close.gt(close.rolling(200, min_periods=200).mean())
    fast_on = close.rolling(50, min_periods=50).mean().gt(close.rolling(200, min_periods=200).mean())
    beta = returns.rolling(252, min_periods=252).cov(market_returns).div(
        market_returns.rolling(252, min_periods=252).var().replace(0, np.nan), axis=0)
    residual = returns - beta.mul(market_returns, axis=0)
    downside = returns.clip(upper=0).pow(2).rolling(60, min_periods=60).mean().pow(.5)
    reversal = -(close / close.shift(5) - 1)
    rank = lambda x: x.where(eligible).rank(axis=1, pct=True)
    trend_score = trend.where(stock_on & fast_on).where(market_on, axis=0)
    signals = {
        "breakout55": (close / close.shift(63)-1).div(vol.replace(0, np.nan)).where(
            close.gt(close.shift(1).rolling(55, min_periods=55).max())),
        "trend50_200": trend_score,
        "market_residual63": residual.rolling(63, min_periods=63).sum().div(vol.replace(0, np.nan)),
        "downside_lowrisk60": (-downside).where(stock_on).where(market_on, axis=0),
        "strong_pullback5": (.5*rank(trend)+.5*rank(reversal)).where(stock_on & reversal.gt(0)),
        "vol_managed_trend": trend_score,
    }
    exposure = (.10 / (market_returns.rolling(60, min_periods=60).std()*np.sqrt(243))).clip(upper=.95)
    return {name: score.where(eligible) for name, score in signals.items()}, exposure


def weight_function(dates, exposure, lag, managed=False):
    def weights(previous_day_index, scores, eligible, held, nav):
        candidates = np.flatnonzero(eligible & np.isfinite(scores))
        selected = candidates[np.argsort(-scores[candidates], kind="stable")][:12]
        # The core treats {} as hold. A nonempty zero target explicitly exits.
        if len(selected) == 0:
            return {0: 0.0}
        signal_day = dates[previous_day_index + 1 - lag]
        budget = float(exposure.loc[signal_day]) if managed else .95
        if not np.isfinite(budget):
            return {0: 0.0}
        return {int(j): min(budget/len(selected), .15) for j in selected}
    return weights
