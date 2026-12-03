"""Feature preprocessing: winsorise -> time-series normalise -> cross-section
normalise -> style neutralise -> select.  Every step is point-in-time.

Leakage policy
--------------
* cross-sectional steps (winsor / zscore / rank / neutralisation) only ever look
  at the cross-section of date *t* -> by construction no future information;
* time-series statistics (median/IQR, selection ICs, proxy betas fitted over a
  training window) are fitted on **training-fold rows only**;
* proxy variables are computed from the same close/volume history available at *t*.

Arrays are long-form ``[n_rows, n_features]`` float32 ordered by
(datetime, instrument); per-date work is done on contiguous blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import labels as lab_mod
from .panel import Panel


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class FeatureConfig:
    winsor_mad: float | None = 5.0
    ts_norm: str = "robust_z"          # none | robust_z
    cs_norm: str = "zscore"            # none | zscore | rank
    neutralize: str = "none"           # none | liq | vol | price | style | style_mom
    neutralize_ridge: float = 1e-8
    select: str = "none"               # none | ic_topk | ic_thresh | corr_prune
    select_k: int = 100
    select_ic_min: float = 0.005
    corr_thresh: float = 0.95
    drop_dead: bool = True
    pred_post: str = "none"            # none | cs_rank

    @classmethod
    def from_dict(cls, d: dict | None) -> "FeatureConfig":
        return cls(**(d or {}))


PROXY_SETS = {
    "liq": ["log_amt"],
    "price": ["log_close"],
    "vol": ["vol20"],
    "style": ["log_amt", "log_close", "vol20"],
    "style_mom": ["log_amt", "log_close", "vol20", "mom20", "mom60", "turn20"],
}


# --------------------------------------------------------------------------- #
# proxy construction (all point-in-time)
# --------------------------------------------------------------------------- #
def build_proxies(raw: pd.DataFrame, panel: Panel, names: list[str]) -> np.ndarray:
    """Return [n_rows, k] float32 proxy matrix (un-normalised)."""
    close = panel.grid(raw["close"].astype("float64"))
    vol = panel.grid(raw["volume"].astype("float64"))
    amt = close * vol
    cache: dict[str, np.ndarray] = {
        "log_amt": np.log(np.where(amt > 0, amt, np.nan)),
        "log_close": np.log(np.where(close > 0, close, np.nan)),
        "vol20": lab_mod.realized_vol(close, 20),
        "mom20": close / np.roll(close, 20, axis=0) - 1.0,
        "mom60": close / np.roll(close, 60, axis=0) - 1.0,
        "turn20": vol / pd.DataFrame(vol).rolling(20, min_periods=10).mean().to_numpy() - 1.0,
    }
    for k in ("mom20", "mom60"):
        cache[k][:60] = np.nan
    cols = []
    for nm in names:
        if nm not in cache:
            raise KeyError(f"unknown proxy {nm!r}; known={sorted(cache)}")
        g = cache[nm]
        cols.append(g[panel.ti, panel.ni])
    return np.column_stack(cols).astype(np.float32)


# --------------------------------------------------------------------------- #
# per-date block operations on long-form arrays
# --------------------------------------------------------------------------- #
def _cs_map(X: np.ndarray, panel: Panel, fn) -> np.ndarray:
    out = np.empty_like(X)
    for _t, s, e in panel.blocks():
        out[s:e] = fn(X[s:e])
    return out


def _cs_winsor(X: np.ndarray, panel: Panel, n_mad: float) -> np.ndarray:
    def fn(b):
        b = np.asarray(b, dtype=np.float64)
        med = np.nanmedian(b, axis=0, keepdims=True)
        mad = np.nanmedian(np.abs(b - med), axis=0, keepdims=True)
        mad = np.where((mad == 0) | ~np.isfinite(mad), np.nan, mad)
        return np.clip(b, med - n_mad * 1.4826 * mad, med + n_mad * 1.4826 * mad)

    return _cs_map(X, panel, fn).astype(np.float32)


def _cs_zscore(X: np.ndarray, panel: Panel) -> np.ndarray:
    def fn(b):
        b = np.asarray(b, dtype=np.float64)
        mu = np.nanmean(b, axis=0, keepdims=True)
        sd = np.nanstd(b, axis=0, keepdims=True)
        sd = np.where((sd == 0) | ~np.isfinite(sd), np.nan, sd)
        return (b - mu) / sd

    return _cs_map(X, panel, fn).astype(np.float32)


def _cs_rank(X: np.ndarray, panel: Panel) -> np.ndarray:
    out = np.empty(X.shape, dtype=np.float32)
    for _t, s, e in panel.blocks():
        b = X[s:e]
        n = b.shape[0]
        if n < 2:
            out[s:e] = np.nan
            continue
        r = np.full(b.shape, np.nan, dtype=np.float64)
        for j in range(b.shape[1]):
            col = b[:, j].astype(np.float64)
            m = np.isfinite(col)
            if m.sum() < 2:
                continue
            order = np.argsort(col[m], kind="stable")
            rr = np.empty(int(m.sum()))
            rr[order] = np.arange(int(m.sum()))
            r[m, j] = rr / (m.sum() - 1) - 0.5
        out[s:e] = r
    return out


def _cs_residualize(X: np.ndarray, P: np.ndarray, panel: Panel, ridge: float) -> np.ndarray:
    """Per date: X <- X - P @ beta, beta from ridge regression of X on [1, P]."""
    out = np.empty_like(X)
    for _t, s, e in panel.blocks():
        Y = np.asarray(X[s:e], dtype=np.float64)
        A = np.asarray(P[s:e], dtype=np.float64)
        n, k = A.shape
        if n < k + 3:
            out[s:e] = X[s:e]
            continue
        A1 = np.column_stack([np.ones(n), A])
        # mask rows with any NaN in A1
        ok = np.isfinite(A1).all(axis=1)
        if ok.sum() < k + 3:
            out[s:e] = X[s:e]
            continue
        A1o = A1[ok]
        Yn = ~np.isfinite(Y)
        G = A1o.T @ A1o + ridge * np.eye(k + 1)
        try:
            Ginv = np.linalg.inv(G)
        except np.linalg.LinAlgError:
            out[s:e] = X[s:e]
            continue
        Yf = np.where(Yn, 0.0, Y)
        Yf[~ok] = 0.0
        # beta = Ginv @ A1o' @ Yf[ok]
        beta = Ginv @ (A1o.T @ Yf[ok])
        R = Yf - A1 @ beta
        R[Yn] = np.nan
        out[s:e] = R
    return out


# --------------------------------------------------------------------------- #
# processor
# --------------------------------------------------------------------------- #
@dataclass
class FeatureProcessor:
    cfg: FeatureConfig = field(default_factory=FeatureConfig)
    proxies: np.ndarray | None = None
    kept_: np.ndarray | None = None
    ts_stats_: dict | None = None
    feature_names_: list[str] | None = None
    diag_: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Pipeline is split in two so the expensive part can be cached across folds:
    #   SHARED  (fold independent, still leak-free): winsor -> cs_norm -> neutralise
    #   FOLD    (fitted on training rows only)     : ts_norm  -> select
    # ------------------------------------------------------------------ #
    def transform_shared(self, X: np.ndarray, panel: Panel) -> np.ndarray:
        out = X
        if self.cfg.winsor_mad is not None:
            out = _cs_winsor(out, panel, self.cfg.winsor_mad)
        if self.cfg.cs_norm == "zscore":
            out = _cs_zscore(out, panel)
        elif self.cfg.cs_norm == "rank":
            out = _cs_rank(out, panel)
        elif self.cfg.cs_norm != "none":
            raise ValueError(f"unknown cs_norm {self.cfg.cs_norm!r}")
        if self.cfg.neutralize != "none":
            if self.proxies is None:
                raise RuntimeError("neutralisation requested but no proxies were built")
            out = _cs_residualize(out, self.proxies, panel, self.cfg.neutralize_ridge)
            out = _cs_zscore(out, panel)
        return np.ascontiguousarray(out, dtype=np.float32)

    def fit_fold(
        self,
        Xs: np.ndarray,
        y: np.ndarray,
        panel: Panel,
        train_rows: np.ndarray,
        feature_names: list[str],
    ) -> "FeatureProcessor":
        """Fit the fold-dependent part on training rows only."""
        self.feature_names_ = list(feature_names)
        _, f = Xs.shape
        train_rows = np.asarray(train_rows)

        # 1) dead / constant column detection on training rows
        alive = np.ones(f, dtype=bool)
        if self.cfg.drop_dead:
            tr = Xs[train_rows]
            frac = np.isfinite(tr).mean(axis=0)
            sd = np.nanstd(tr, axis=0)
            alive = (frac >= 0.05) & np.isfinite(sd) & (sd > 0)
            if alive.sum() == 0:
                raise RuntimeError("all features were dropped as dead")
        self.diag_["n_alive"] = int(alive.sum())
        self.diag_["n_dropped_dead"] = int((~alive).sum())

        # 2) time-series robust stats on training rows
        Xtr = Xs[train_rows]
        if self.cfg.ts_norm == "robust_z":
            med = np.nanmedian(Xtr, axis=0)
            q75 = np.nanpercentile(Xtr, 75, axis=0)
            q25 = np.nanpercentile(Xtr, 25, axis=0)
            iqr = q75 - q25
            iqr = np.where((iqr == 0) | ~np.isfinite(iqr), np.nan, iqr)
            self.ts_stats_ = {"med": med, "iqr": iqr}
        elif self.cfg.ts_norm != "none":
            raise ValueError(f"unknown ts_norm {self.cfg.ts_norm!r}")

        # 3) selection using training-fold ICs
        kept = alive.copy()
        if self.cfg.select != "none":
            ic = self._train_ic(Xs, y, panel, train_rows)
            self.diag_["train_abs_ic_max"] = float(np.nanmax(np.abs(ic)))
            self.diag_["train_abs_ic_mean"] = float(np.nanmean(np.abs(ic)))
            rank = np.argsort(-np.nan_to_num(np.abs(ic), nan=-1.0))
            if self.cfg.select == "ic_topk":
                k = int(min(self.cfg.select_k, int(alive.sum())))
                sel = np.zeros(f, dtype=bool)
                sel[rank[:k]] = True
                kept &= sel
            elif self.cfg.select == "ic_thresh":
                kept &= np.isfinite(ic) & (np.abs(ic) >= self.cfg.select_ic_min)
            elif self.cfg.select == "corr_prune":
                kept &= self._corr_prune(Xs, panel, train_rows, rank, alive)
            else:
                raise ValueError(f"unknown select {self.cfg.select!r}")
        if kept.sum() == 0:
            raise RuntimeError("feature selection removed every feature")
        self.kept_ = kept
        self.diag_["n_selected"] = int(kept.sum())
        return self

    def transform_fold(self, Xs: np.ndarray) -> np.ndarray:
        out = Xs
        if self.ts_stats_ is not None:
            out = (out - self.ts_stats_["med"]) / self.ts_stats_["iqr"]
            np.clip(out, -3.0, 3.0, out=out)
        if self.kept_ is not None:
            out = out[:, self.kept_]
        return np.ascontiguousarray(out, dtype=np.float32)

    # kept for backwards compatibility / single-shot use
    def fit(self, X, y, panel, train_rows, feature_names):
        Xs = self.transform_shared(X, panel)
        self.fit_fold(Xs, y, panel, train_rows, feature_names)
        return self

    def transform(self, X: np.ndarray, panel: Panel) -> np.ndarray:
        return self.transform_fold(self.transform_shared(X, panel))


    def _train_ic(self, X, y, panel, train_rows) -> np.ndarray:
        """Mean daily Pearson IC per feature over training rows."""
        f = X.shape[1]
        acc = np.zeros(f)
        cnt = np.zeros(f)
        tr = np.zeros(X.shape[0], dtype=bool)
        tr[train_rows] = True
        for _t, s, e in panel.blocks():
            m = tr[s:e]
            if m.sum() < 20:
                continue
            b = np.asarray(X[s:e][m], dtype=np.float64)
            yy = np.asarray(y[s:e][m], dtype=np.float64)
            oky = np.isfinite(yy)
            if oky.sum() < 20:
                continue
            b = b[oky]
            yy = yy[oky]
            b = b - np.nanmean(b, axis=0, keepdims=True)
            yy0 = yy - yy.mean()
            denom = np.sqrt(np.nansum(b ** 2, axis=0)) * np.sqrt((yy0 ** 2).sum())
            denom = np.where((denom == 0) | ~np.isfinite(denom), np.nan, denom)
            num = np.nansum(b * yy0[:, None], axis=0)
            ic = num / denom
            ok = np.isfinite(ic)
            acc[ok] += ic[ok]
            cnt[ok] += 1
        cnt = np.where(cnt == 0, np.nan, cnt)
        return acc / cnt

    def _corr_prune(self, X, panel, train_rows, rank, alive) -> np.ndarray:
        """Greedy: walk features best-|IC| first, drop those too correlated with a kept one."""
        order = [j for j in rank if alive[j]]
        # correlation on a subsample of training rows for speed
        sub = train_rows[:: max(1, len(train_rows) // 60000)]
        Z = np.asarray(X[sub], dtype=np.float64)
        keep = np.zeros(X.shape[1], dtype=bool)
        kept_cols: list[int] = []
        # standardise once
        mu = np.nanmean(Z, axis=0)
        sd = np.nanstd(Z, axis=0)
        sd = np.where((sd == 0) | ~np.isfinite(sd), np.nan, sd)
        Z = (Z - mu) / sd
        Z = np.nan_to_num(Z, nan=0.0)
        Zm = (Z - Z.mean(axis=0)) / np.where(Z.std(axis=0) == 0, np.nan, Z.std(axis=0))
        Zm = np.nan_to_num(Zm, nan=0.0)
        for j in order:
            if kept_cols:
                c = np.abs(Zm[:, kept_cols].T @ Zm[:, j]) / len(Zm)
                if np.nanmax(c) > self.cfg.corr_thresh:
                    continue
            keep[j] = True
            kept_cols.append(j)
        return keep

    # ---- transform --------------------------------------------------------
    def kept_names(self) -> list[str]:
        if self.feature_names_ is None:
            return []
        if self.kept_ is None:
            return list(self.feature_names_)
        return [n for n, k in zip(self.feature_names_, self.kept_) if k]
