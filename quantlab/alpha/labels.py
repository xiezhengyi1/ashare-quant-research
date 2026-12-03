"""Label engineering.

Timeline convention (matches qlib's Alpha158 baseline, verified against
``experiments/csi300_alpha158_lightgbm`` artifacts):

  * a decision made at date *t* uses features computed from data up to close(*t*);
  * qlib's backtest executes that signal at close(*t+1*) (``shift=1`` in
    ``TopkDropoutStrategy``);
  * baseline label ``LABEL0`` = ``Ref($close,-2)/Ref($close,-1) - 1`` at *t*, i.e.
    ``close(t+2)/close(t+1) - 1`` -- exactly the return earned while holding from
    close(t+1) to close(t+2).

Generalised: ``fwd(t) = close(t + delay + horizon) / close(t + delay) - 1`` with
``delay = 1``.  A sample at *t* therefore consumes prices up to
``t + delay + horizon``; this is the quantity used to purge train/valid/test
boundaries in :mod:`quantlab.alpha.cv`.

Note: ``$close`` in this dataset is already corporate-action adjusted (verified:
``pct_change($close)`` reproduces the stored ``$change`` field to 3.6e-8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Panel, cs_rank, cs_winsor


def close_grid(raw: pd.DataFrame, panel: Panel) -> np.ndarray:
    return panel.grid(raw["close"].astype("float64"))


def forward_return(close: np.ndarray, delay: int, horizon: int) -> np.ndarray:
    """[T, N] grid of close(t+delay+horizon)/close(t+delay) - 1."""
    t, _ = close.shape
    k0, k1 = int(delay), int(delay + horizon)
    out = np.full(close.shape, np.nan, dtype=np.float64)
    n = t - k1
    if n > 0:
        # out[i] = close[i + k1] / close[i + k0] - 1
        out[:n] = close[k0 : n + k0] / close[k1:] - 1.0
    return out


def realized_vol(close: np.ndarray, window: int = 20) -> np.ndarray:
    """Rolling std of daily returns ending at t (point-in-time, no look-ahead)."""
    ret = np.full_like(close, np.nan, dtype=np.float64)
    ret[1:] = close[1:] / close[:-1] - 1.0
    v = pd.DataFrame(ret).rolling(window, min_periods=max(5, window // 2)).std().to_numpy()
    return v


def make_label(
    raw: pd.DataFrame,
    panel: Panel,
    horizon: int = 1,
    delay: int = 1,
    kind: str = "raw",
    vol_window: int = 20,
    winsor_mad: float | None = None,
    name: str = "label",
) -> pd.Series:
    """Build a point-in-time label series.

    kind:
      ``raw``     -> forward return
      ``vol_adj`` -> forward return / (realized daily vol * sqrt(horizon))
      ``cs_rank`` -> per-date cross-sectional percentile rank of the raw forward return
    """
    close = close_grid(raw, panel)
    fwd = forward_return(close, delay, horizon)

    if kind == "raw":
        lab = fwd
    elif kind == "vol_adj":
        vol = realized_vol(close, vol_window)
        denom = vol * np.sqrt(horizon)
        denom = np.where((denom <= 0) | ~np.isfinite(denom), np.nan, denom)
        lab = fwd / denom
    elif kind == "cs_rank":
        lab = cs_rank(fwd)
    else:
        raise ValueError(f"unknown label kind {kind!r}")

    if winsor_mad is not None:
        lab = cs_winsor(lab, winsor_mad)

    return panel.from_grid(lab, name=name)


def label_consumption_days(horizon: int, delay: int = 1) -> int:
    """Trading days a label at t needs into the future: label uses close(t+delay+horizon)."""
    return int(delay + horizon)
