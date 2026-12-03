"""Trailing price signals and a rank buffer; no fitted predictive model."""
import numpy as np


def make_signals(close, eligible):
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(60, min_periods=60).std()
    medium = close.shift(20) / close.shift(252) - 1
    reversal = -(close / close.shift(5) - 1)
    trend = close.shift(5) / close.shift(60) - 1
    rank = lambda frame: frame.where(eligible).rank(axis=1, pct=True)
    return {
        "momentum20": close / close.shift(20) - 1,
        "momentum252_skip20": medium,
        "reversal5": reversal,
        "low_volatility60": -vol,
        "risk_scaled_momentum": medium / vol.where(vol > 0),
        "trend_pullback": .5 * rank(trend) + .5 * rank(reversal),
    }


def portfolio_weights(scores, eligible, held, *, top_k=12, buffer_rank=None):
    candidates = np.flatnonzero(eligible & np.isfinite(scores))
    order = candidates[np.argsort(-scores[candidates], kind="stable")].tolist()
    keep = [] if buffer_rank is None else [j for j in order[:buffer_rank] if j in held][:top_k]
    selected = keep + [j for j in order if j not in keep][:top_k - len(keep)]
    return {j: .95 / len(selected) for j in selected}
