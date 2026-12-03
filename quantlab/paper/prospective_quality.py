"""Frozen quality/value signal schedule for the event-aware simulation engine."""
import pandas as pd


def frozen_weights(dates, codes, signal, rebalance_every=20, holding_sessions=60):
    """First signal: first completed exchange session after recorded decision.

    The engine executes at the next session's open (lag=1). Dates must be actual
    exchange sessions, with current historical eligibility supplied by the caller.
    No new stock selections or refreshed fundamentals enter this fixed episode.
    """
    session_closes = pd.DatetimeIndex(dates).tz_localize('Asia/Shanghai') + pd.Timedelta(hours=15)
    decision = pd.Timestamp(signal['decision_at'])
    observed = pd.Timestamp(signal['available_at'])
    assert observed <= decision
    active = session_closes > decision
    targets = {codes.index(row['symbol']): row['target_weight'] for row in signal['selections']}
    assert max(targets.values()) <= .15 and sum(targets.values()) <= .950000001

    def weights(i, scores, eligible, held, nav):
        if not active[i]:
            return {0: 0.}
        age = int(active[:i+1].sum()) - 1
        if age >= holding_sessions:
            return {0: 0.}
        if age % rebalance_every:
            return {}
        return {j: weight if eligible[j] else 0. for j, weight in targets.items()}

    return weights
