"""Small shared network and fixed capital allocations in one account."""
import numpy as np
import torch
from torch import nn


class SharedMLP(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(feature_count,32),nn.ReLU(),nn.Dropout(.1),
                                    nn.Linear(32,16),nn.ReLU())
        self.heads = nn.Linear(16,3)

    def forward(self, x):
        return self.heads(self.shared(x))


def auxiliary_targets(close, amount, horizon=20):
    future_vol = close.pct_change(fill_method=None).rolling(horizon,min_periods=horizon).std().shift(-(horizon+1))
    future_amount = amount.rolling(horizon,min_periods=horizon).mean().shift(-(horizon+1))
    volume_shock = np.log(future_amount/amount.rolling(horizon,min_periods=horizon).mean())
    return future_vol, volume_shock


class StrategyAllocation:
    def __init__(self, legs, scores, raw_prices):
        self.legs = legs  # (signal name, capital fraction, target count)
        self.scores = scores
        self.raw_prices = raw_prices
        self.decisions = []

    def __call__(self, i, score, eligible, held, nav):
        weights = {j:0. for j in held}
        for name, fraction, count in self.legs:
            values = self.scores[name][i]
            affordable = self.raw_prices[i]*100 <= nav*.95*fraction/count
            candidates = np.flatnonzero(eligible & affordable & np.isfinite(values))
            ordered = candidates[np.argsort(-values[candidates],kind="stable")]
            selected = ordered[:count].tolist()
            self.decisions.append(dict(signal_position=i,leg=name,selected=selected))
            # Fixed per-name budget. Missing choices remain cash, without redistribution.
            for j in selected:
                weights[j] = weights.get(j,0.) + .95*fraction/count
        return {j:min(w,.15) for j,w in weights.items()}
