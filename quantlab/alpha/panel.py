"""Panel helpers: fast long <-> (date x instrument) grid conversions.

The panels are ~1.1M rows x ~158 columns.  Doing cross-sectional (per-date) maths
with ``groupby`` is far too slow, so we scatter each column into a dense
``[n_dates, n_instruments]`` float32 grid, operate with numpy, and gather back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Panel:
    """Fixed (calendar, instruments) frame describing a long MultiIndex."""

    def __init__(self, calendar: pd.DatetimeIndex, instruments: list[str], index: pd.MultiIndex | None = None):
        self.calendar = pd.DatetimeIndex(calendar)
        self.instruments = list(instruments)
        self.t_index = {d: i for i, d in enumerate(self.calendar)}
        self.i_index = {s: i for i, s in enumerate(self.instruments)}
        self.n_t = len(self.calendar)
        self.n_i = len(self.instruments)
        if index is None:
            ii = pd.MultiIndex.from_product([self.calendar, self.instruments], names=["datetime", "instrument"])
            index = ii
        self.index = index
        dts = index.get_level_values(0)
        insts = index.get_level_values(1)
        ti = np.fromiter((self.t_index[d] for d in dts), dtype=np.int32, count=len(index))
        ni = np.fromiter((self.i_index[s] for s in insts), dtype=np.int32, count=len(index))
        self.ti, self.ni = ti, ni
        self.n_rows = len(index)
        # row order stability check
        self._sorted = bool(index.is_monotonic_increasing)
        # contiguous per-date blocks (valid when the index is sorted by datetime)
        self.date_codes = ti  # same thing for a sorted index
        counts = np.bincount(ti, minlength=self.n_t)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.block_starts = starts
        self.block_counts = counts
        self.n_dates_present = int((counts > 0).sum())

    def blocks(self):
        """Yield (date_code, start, stop) for every date present in the index."""
        for t in range(self.n_t):
            c = self.block_counts[t]
            if c:
                s = self.block_starts[t]
                yield t, s, s + c

    # ---------------------------------------------------------------- grid io
    def grid(self, s: pd.Series, dtype=np.float32) -> np.ndarray:
        g = np.full((self.n_t, self.n_i), np.nan, dtype=np.float64)
        g[self.ti, self.ni] = s.reindex(self.index).to_numpy(dtype=np.float64, na_value=np.nan)
        return g.astype(dtype)

    def from_grid(self, g: np.ndarray, name: str | None = None) -> pd.Series:
        v = np.asarray(g)[self.ti, self.ni]
        return pd.Series(v, index=self.index, name=name)

    def frame_from_grids(self, grids: dict[str, np.ndarray]) -> pd.DataFrame:
        cols = {k: np.asarray(v)[self.ti, self.ni] for k, v in grids.items()}
        return pd.DataFrame(cols, index=self.index)

    def frame_apply(self, df: pd.DataFrame, fn, out_dtype=np.float32) -> pd.DataFrame:
        """Apply ``fn(grid_1col: np.ndarray) -> np.ndarray`` column by column."""
        out = np.empty((self.n_rows, df.shape[1]), dtype=out_dtype)
        for j, c in enumerate(df.columns):
            g = self.grid(df[c])
            r = fn(g)
            out[:, j] = np.asarray(r)[self.ti, self.ni]
        return pd.DataFrame(out, index=df.index, columns=df.columns)


# --------------------------------------------------------------------------- #
# cross-sectional / time-series primitives on [T, N] grids
# --------------------------------------------------------------------------- #
def cs_zscore(g: np.ndarray) -> np.ndarray:
    mu = np.nanmean(g, axis=1, keepdims=True)
    sd = np.nanstd(g, axis=1, keepdims=True)
    sd = np.where((sd == 0) | ~np.isfinite(sd), np.nan, sd)
    return (g - mu) / sd


def cs_rank(g: np.ndarray) -> np.ndarray:
    """Per-date percentile rank in [-0.5, 0.5] (NaNs stay NaN)."""
    out = np.full(g.shape, np.nan, dtype=np.float64)
    for t in range(g.shape[0]):
        row = g[t]
        m = np.isfinite(row)
        n = int(m.sum())
        if n < 2:
            continue
        order = np.argsort(row[m], kind="stable")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        out[t, m] = ranks / (n - 1) - 0.5
    return out


def cs_demean(g: np.ndarray) -> np.ndarray:
    return g - np.nanmean(g, axis=1, keepdims=True)


def cs_winsor(g: np.ndarray, n_mad: float = 5.0) -> np.ndarray:
    med = np.nanmedian(g, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(g - med), axis=1, keepdims=True)
    mad = np.where((mad == 0) | ~np.isfinite(mad), np.nan, mad)
    lo, hi = med - n_mad * 1.4826 * mad, med + n_mad * 1.4826 * mad
    return np.clip(g, lo, hi)


def ts_robust_z(g: np.ndarray, fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Robust z-score along time (axis 0), statistics fitted on ``fit_mask`` rows."""
    if fit_mask is None:
        fit = g
    else:
        fit = np.where(fit_mask[:, None], g, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(fit, axis=0, keepdims=True)
        q75 = np.nanpercentile(fit, 75, axis=0, keepdims=True)
        q25 = np.nanpercentile(fit, 25, axis=0, keepdims=True)
    iqr = q75 - q25
    iqr = np.where((iqr == 0) | ~np.isfinite(iqr), np.nan, iqr)
    z = (g - med) / iqr
    return np.clip(z, -3.0, 3.0)
