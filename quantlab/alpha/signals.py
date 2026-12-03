"""Score-space post-processing (point-in-time, cross-sectional only)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _group_apply(pred: pd.Series, other: pd.DataFrame | None, fn):
    df = pred.rename("__p").to_frame()
    if other is not None and not other.empty:
        df = df.join(other, how="left")
    g = df.groupby(level=0, sort=False)
    out = g.apply(fn)
    if isinstance(out, pd.DataFrame):
        out = out.iloc[:, 0]
    out.index = out.index.droplevel(0)
    return out.reindex(pred.index)


def rank_transform(pred: pd.Series) -> pd.Series:
    """Per-date percentile rank mapped to [-0.5, 0.5]."""

    def fn(x):
        p = x["__p"].to_numpy(dtype=float)
        m = np.isfinite(p)
        r = np.full(p.shape, np.nan)
        if m.sum() >= 2:
            order = np.argsort(p[m], kind="stable")
            rr = np.empty(int(m.sum()))
            rr[order] = np.arange(int(m.sum()))
            r[m] = rr / (m.sum() - 1) - 0.5
        return pd.Series(r, index=x.index)

    return _group_apply(pred, None, fn)


def neutralize_score(pred: pd.Series, proxies: pd.DataFrame, ridge: float = 1e-8) -> pd.Series:
    """Per date, remove the cross-sectional projection of the score on proxies.

    ``proxies`` must be a DataFrame aligned to ``pred`` (same MultiIndex).
    """
    if proxies is None or proxies.empty:
        return pred

    def fn(x):
        p = x["__p"].to_numpy(dtype=float)
        A = x[proxies.columns].to_numpy(dtype=float)
        n, k = A.shape
        ok = np.isfinite(p) & np.isfinite(A).all(axis=1)
        out = p.copy()
        if ok.sum() < k + 3:
            return pd.Series(out, index=x.index)
        A1 = np.column_stack([np.ones(int(ok.sum())), A[ok]])
        y = p[ok]
        G = A1.T @ A1 + ridge * np.eye(k + 1)
        try:
            beta = np.linalg.solve(G, A1.T @ y)
        except np.linalg.LinAlgError:
            return pd.Series(out, index=x.index)
        out[ok] = y - A1 @ beta
        return pd.Series(out, index=x.index)

    return _group_apply(pred, proxies, fn)


def winsorize_score(pred: pd.Series, n_mad: float = 5.0) -> pd.Series:
    def fn(x):
        p = x["__p"].to_numpy(dtype=float)
        med = np.nanmedian(p)
        mad = np.nanmedian(np.abs(p - med))
        if not np.isfinite(mad) or mad == 0:
            return pd.Series(p, index=x.index)
        lo, hi = med - n_mad * 1.4826 * mad, med + n_mad * 1.4826 * mad
        return pd.Series(np.clip(p, lo, hi), index=x.index)

    return _group_apply(pred, None, fn)
