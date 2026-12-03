"""Measure sensitivity of the training win rate to duplicate ETF exposure."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_new_listings_v12 import Rule, inputs, model, schedule
from .stability_v3 import indicators


def main():
    bars, actions, _ = inputs("train")
    signals, corr, volatility = model(bars, actions)
    price = signals["persistent_extension"]
    _, _, returns, _ = indicators(bars, actions)
    quoted = bars["close"].notna()
    returns = returns.where(quoted & quoted.shift(fill_value=False))
    raw = returns.to_numpy()
    equal = np.full(raw.shape, np.nan)
    weighted = equal.copy()
    benchmark_gap = np.full(len(raw), np.nan)
    reclassified = benchmark_gap.copy()
    for i, day in enumerate(raw):
        names = np.flatnonzero(np.isfinite(day) & np.isfinite(np.diag(corr[i])))
        if len(names) < 10:
            continue
        moves = day[names]
        local = corr[i][np.ix_(names, names)]
        weights = 1. / (local >= .82).sum(axis=1)
        order = np.argsort(moves, kind="stable")
        mid = np.median(moves)
        weighted_mid = moves[order[np.searchsorted(np.cumsum(weights[order]), .5*weights.sum())]]
        equal[i, names] = moves > mid
        weighted[i, names] = moves > weighted_mid
        benchmark_gap[i] = abs(mid-weighted_mid)*10_000
        reclassified[i] = (equal[i, names] != weighted[i, names]).mean()

    ranks = []
    for values in (equal, weighted):
        flags = pd.DataFrame(values, index=returns.index, columns=returns.columns)
        ranks.append(flags.rolling(42, min_periods=38).mean().where(price.notna()).rank(axis=1, pct=True))
    similarity = ranks[0].corrwith(ranks[1], axis=1, method="spearman")
    gap = pd.Series(benchmark_gap, index=returns.index)
    changed = pd.Series(reclassified, index=returns.index)
    rule = Rule("benchmark_audit", 20, 2, .22)
    for fold, bounds in FOLDS.items():
        dates = returns.loc[slice(*bounds)].index
        refreshes, changes = 0, 0
        for phase in rule.phases:
            plain, adjusted = [schedule(.75*price+.25*ranking, corr, volatility, dates, rule, phase)
                               for ranking in ranks]
            refresh = plain.notna().any(axis=1)
            assert refresh.equals(adjusted.notna().any(axis=1))
            refreshes += int(refresh.sum())
            changes += int((plain.gt(0) != adjusted.gt(0)).any(axis=1).sum())
        print(fold, f"median_gap_bps={gap.loc[dates].median():.2f}",
              f"median_reclassified={changed.loc[dates].median():.4f}",
              f"median_rank_correlation={similarity.loc[dates].median():.4f}",
              f"refreshes_with_different_holdings={changes}/{refreshes}")


if __name__ == "__main__":
    main()
