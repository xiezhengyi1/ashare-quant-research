"""Training-only diagnostics for relative winning-day frequency."""

import numpy as np

from .stability_v3 import indicators


def _win_frequencies(bars, actions):
    close = bars["close"]
    _, _, returns, _ = indicators(bars, actions)
    valid = close.notna() & close.shift(1).notna() & np.isfinite(returns)
    observed = returns.where(valid)
    median = observed.median(axis=1).where(valid.sum(axis=1).ge(10))
    sample = observed.notna()
    relative = observed.gt(median, axis=0).astype(float).where(sample).where(median.notna(), axis=0)
    absolute = observed.gt(0).astype(float).where(sample).where(median.notna(), axis=0)
    frequency = {
        "relative": relative.rolling(42, min_periods=38).mean(),
        "absolute": absolute.rolling(42, min_periods=38).mean(),
        "relative21": relative.rolling(21, min_periods=19).mean(),
        "relative63": relative.rolling(63, min_periods=57).mean(),
    }
    return {name: value.where(median.notna(), axis=0) for name, value in frequency.items()}, valid, median


def win_rate_scores(bars, actions, price):
    """Return the unchanged price score and the specified win-frequency arms."""
    frequency, _, _ = _win_frequencies(bars, actions)
    rank = {name: values.where(price.notna()).rank(axis=1, pct=True) for name, values in frequency.items()}
    return {
        "baseline": price,
        "relative": .75 * price + .25 * rank["relative"],
        "absolute": .75 * price + .25 * rank["absolute"],
        "sign_only": rank["relative"],
        "relative21": .75 * price + .25 * rank["relative21"],
        "relative63": .75 * price + .25 * rank["relative63"],
    }
