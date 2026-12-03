"""Date-local factor ranks and an explicitly future training target."""
import numpy as np


def factor_frames(close, op, high, low, raw_close, amount):
    returns = close.pct_change(fill_method=None)
    vol20 = returns.rolling(20, min_periods=20).std()
    vol60 = returns.rolling(60, min_periods=60).std()
    for horizon in [1, 5, 20, 60, 120, 252]:
        yield f"return{horizon}", close / close.shift(horizon) - 1
    yield "momentum252_skip20", close.shift(20) / close.shift(252) - 1
    yield "volatility20", vol20
    yield "volatility60", vol60
    yield "price_ma20", close / close.rolling(20, min_periods=20).mean() - 1
    yield "price_ma60", close / close.rolling(60, min_periods=60).mean() - 1
    yield "amount5_20", amount.rolling(5, min_periods=5).mean() / amount.rolling(20, min_periods=20).mean()
    yield "amount20_60", amount.rolling(20, min_periods=20).mean() / amount.rolling(60, min_periods=60).mean()
    yield "raw_price", raw_close
    yield "range20", ((high - low) / close).rolling(20, min_periods=20).mean()
    yield "opening_gap", op / close.shift(1) - 1
    yield "risk_scaled_momentum", (close.shift(20) / close.shift(252) - 1) / vol60.where(vol60 > 0)


def ranked_design(frames, eligible):
    t_idx, j_idx = np.nonzero(eligible.to_numpy())
    names, columns = [], []
    for name, frame in frames:
        ranked = frame.where(eligible & np.isfinite(frame)).rank(axis=1, pct=True) - .5
        names.append(name)
        columns.append(ranked.to_numpy()[t_idx, j_idx].astype(np.float32))
    return names, np.column_stack(columns), t_idx, j_idx


def forward_open_return(op, eligible, horizon=20):
    return (op.shift(-(horizon + 1)) / op.shift(-1) - 1).where(eligible)
