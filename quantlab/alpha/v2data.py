"""V2 data assembly: point-in-time universe -> wide frames -> long feature matrix.

Orientation
-----------
``quantlab.core.io.Panel`` returns **wide** (date x code) frames.  Feature
engineering is done wide (fast, vectorised), but the assembled design matrix is
kept **long** ``[n_universe_rows, n_features]`` because the investable universe
is only ~300 names per day while the panel has ~6000 codes -- long storage is
~20x smaller and is what LightGBM wants anyway.

Row order is ``(datetime, instrument)`` ascending, so every date occupies a
contiguous block; all cross-sectional work is therefore a per-block numpy op.

Nothing here ever reads data after ``t``: rolling operators look backwards only,
the universe rule uses trailing medians, and labels (the only forward-looking
quantity) are consumed exclusively as a training target.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import UniverseSpec
from ..core import universe as core_universe
from ..core.io import Panel
from . import npf

ALPHA_CACHE = Path(__file__).resolve().parent.parent.parent / "experiments" / "alpha_lab" / "_cache"

# Bump whenever the layout/semantics of a cached artefact changes, so stale
# caches can never silently feed an experiment.
CACHE_VERSION = "v5_pit_identity"

FRAME_FIELDS = ("open", "high", "low", "close", "vwap", "volume", "factor", "change")


# --------------------------------------------------------------------------- #
# long <-> wide helper
# --------------------------------------------------------------------------- #
class LongPanel:
    """Maps between the long row order and wide (date x code) arrays."""

    def __init__(self, t_idx: np.ndarray, j_idx: np.ndarray, n_dates: int, n_codes: int):
        self.t_idx = np.asarray(t_idx, dtype=np.int64)
        self.j_idx = np.asarray(j_idx, dtype=np.int64)
        self.n_dates = int(n_dates)
        self.n_codes = int(n_codes)
        self.n_rows = len(self.t_idx)
        counts = np.bincount(self.t_idx, minlength=self.n_dates)
        self.block_starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.block_counts = counts

    def blocks(self):
        for t in range(self.n_dates):
            c = self.block_counts[t]
            if c:
                s = self.block_starts[t]
                yield t, s, s + c

    def scatter(self, v: np.ndarray, dtype=np.float32) -> np.ndarray:
        out = np.full((self.n_dates, self.n_codes), np.nan, dtype=dtype)
        out[self.t_idx, self.j_idx] = np.asarray(v, dtype=dtype)
        return out

    def scatter_wide(self, wide: np.ndarray) -> np.ndarray:
        """Extract the universe rows out of a wide [T, n_codes] array."""
        return wide[self.t_idx, self.j_idx]


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def default_cfg() -> dict:
    return {
        "name": "unnamed",
        "seed": 42,
        "data": {
            "provider_uri": "data/qlib/cn_data_v2",
            "start": "2005-01-04",
            "end": "2023-12-31",
            "base_market": "univ_liquid300",  # rules-based pool; index PIT candidates require official-date verification
            "exclude_bj": True,
            "universe": {
                "min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                "liquidity_window": 60, "drop_illiquid_quantile": 0.0,
                "top_n": 0, "cooldown_days": 60,
            },
        },
        "features": {
            "vwap": "real",               # real | None | hlc3 | ohlc4 | hl2
            "extra": [],                  # liquidity | range | longmom
            "winsor_mad": 5.0,
            "ts_norm": "none",            # none | robust_z
            "cs_norm": "zscore",          # none | zscore | rank
            "neutralize": "none",         # none | liq | vol | price | style | style_mom
            "select": "none",             # none | ic_topk | ic_thresh
            "select_k": 100,
            "select_ic_min": 0.005,
            "drop_dead": True,
        },
        "label": {"kind": "next", "horizon": 1, "vol_adj": False, "vol_window": 20,
                  "winsor_mad": None, "rank": False},
        "cv": {
            "test_start": "2015-01-01",
            "test_end": "2023-12-31",
            "train_span": 1500,
            "valid_span": 250,
            "test_span": 250,
            "step": 250,
            "embargo_days": 5,
            "label_horizon": 21,          # canonical, held FIXED so all experiments share folds
            "mode": "expanding",
            "min_train": 500,
        },
        "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
        "sample_weight": {"kind": "none", "half_life_years": 3.0},
        "score": {"post": "none", "neutralize": "none"},
        "portfolio": {"top_k": 50, "n_drop": 5, "max_weight": 0.05, "signal_lag": 1,
                      "deal_price": "open", "risk_degree": 0.95, "rebalance_mode": "set_change",
                      "participation_limit": 0.10, "weight_fn": "topk_dropout"},
        "cost": {"scale": 1.0, "buy_cost": 0.0005, "sell_cost": 0.0015, "min_cost": 5.0, "slippage_bps": 5.0},
        "audit": {},
    }


def deep_update(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent.parent / path
    return path


def _hash(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# base data (expensive; cached)
# --------------------------------------------------------------------------- #
@dataclass
class BaseData:
    panel: Panel
    calendar: pd.DatetimeIndex
    codes: list[str]
    frames: dict
    univ_mask: np.ndarray          # [T, n_codes] bool
    long: LongPanel
    volume_scale: float = 1.0      # close*volume*scale == real CNY turnover
    meta: dict = field(default_factory=dict)

    def wide_universe(self) -> pd.DataFrame:
        return pd.DataFrame(self.univ_mask, index=self.calendar, columns=self.codes)


def build_base(cfg: dict, use_cache: bool = True, verbose: bool = True) -> BaseData:
    d = cfg["data"]
    uri = _resolve(d["provider_uri"])
    panel = Panel(uri)
    cal_all = panel.calendar
    lo = int(cal_all.searchsorted(pd.Timestamp(d["start"]), side="left"))
    hi = int(cal_all.searchsorted(pd.Timestamp(d["end"]), side="right"))
    cal = cal_all[lo:hi]

    instrument_path = uri / "instruments" / f"{d['base_market'] or 'all'}.txt"
    instrument_sha256 = hashlib.sha256(instrument_path.read_bytes()).hexdigest()
    key = _hash(CACHE_VERSION, uri, d["start"], d["end"], json.dumps(d["universe"], sort_keys=True),
                d.get("base_market"), d["exclude_bj"], instrument_sha256)
    cache = ALPHA_CACHE / f"base_{key}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        codes = list(z["codes"])
        frames = {f: pd.DataFrame(z[f"frame_{f}"], index=cal, columns=codes) for f in FRAME_FIELDS}
        univ_mask = z["univ_mask"].astype(bool)
        t_idx, j_idx = z["t_idx"], z["j_idx"]
        if verbose:
            print(f"[base] cache hit {cache.name} codes={len(codes)} rows={len(t_idx)}")
        return BaseData(panel, cal, codes, frames, univ_mask,
                        LongPanel(t_idx, j_idx, len(cal), len(codes)),
                        float(z["volume_scale"]) if "volume_scale" in z else 1.0,
                        {"cache": str(cache), "n_codes_all": len(panel.codes("all")),
                         "base_key": key, "instrument_sha256": instrument_sha256})

    if verbose:
        print("[base] building (first time) ...")
    # Indices (SH000300, SH000852, ...) live in instruments/all.txt but must never
    # enter a stock cross-section -- their factor is a meaningless constant and
    # their price is an index level that would dominate any cross-sectional rank.
    from ..config import is_stock_code

    stock_codes = [c for c in panel.codes("all") if is_stock_code(c)]
    if d.get("exclude_bj", True):
        # Beijing exchange data is truncated wholesale at 2025-09-30 in this dump,
        # and BJ names are essentially absent from the verified liquid universe.
        stock_codes = [c for c in stock_codes if not c.upper().startswith("BJ")]
    vscale = panel.volume_scale()
    close_all = panel.load("close", market="all", codes=stock_codes, start=d["start"], end=d["end"])
    volume_all = panel.load("volume", market="all", codes=stock_codes, start=d["start"], end=d["end"])
    factor_all = panel.load("factor", market="all", codes=stock_codes, start=d["start"], end=d["end"])
    # volume is in LOTS in cn_data_v2 (scale=100) and in SHARES in the legacy dump
    # (scale=1); `volume_scale()` detects this from amount.day.bin.  Getting it
    # wrong by 100x silently destroys the liquidity screen and the capacity cap.
    amount_all = close_all * volume_all * vscale
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_close_all = close_all / factor_all.replace(0.0, np.nan)

    spec = UniverseSpec(**d["universe"])
    base_mask = None
    if d.get("base_market"):
        base_mask = core_universe.index_membership(panel, d["base_market"], stock_codes)
        base_mask = base_mask.loc[cal]
    univ = core_universe.build_universe_mask(
        close_all, raw_close_all, amount_all, spec=spec, base_mask=base_mask
    )
    assert univ.index.equals(cal), "universe index mismatch"

    ever = univ.to_numpy().any(axis=0)
    codes = [c for c, e in zip(close_all.columns, ever) if e]
    if verbose:
        per_day = univ.to_numpy().sum(axis=1)
        print(f"[base] volume_scale={vscale} universe codes(ever)={len(codes)} "
              f"members/day mean={per_day.mean():.1f} min={per_day.min()} max={per_day.max()}")

    del close_all, volume_all, amount_all, raw_close_all
    frames = {f: panel.load(f, codes=codes, start=d["start"], end=d["end"]) for f in FRAME_FIELDS}
    univ_mask = univ[codes].to_numpy()
    # np.nonzero(A) on a (T, C) array yields (date_idx, code_idx) -- do NOT transpose
    t_idx, j_idx = np.nonzero(univ_mask)
    order = np.lexsort((j_idx, t_idx))
    t_idx, j_idx = t_idx[order].astype(np.int64), j_idx[order].astype(np.int64)
    if verbose:
        print(f"[base] long rows={len(t_idx)}")

    if use_cache:
        ALPHA_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".npz.tmp")
        with open(tmp, "wb") as fh:      # np.savez appends .npz to a str path
            np.savez(
                fh, codes=np.array(codes, dtype=object), univ_mask=univ_mask,
                t_idx=t_idx, j_idx=j_idx, volume_scale=np.float64(vscale),
                **{f"frame_{f}": frames[f].to_numpy(dtype=np.float32) for f in FRAME_FIELDS},
            )
        os.replace(tmp, cache)
        if verbose:
            print(f"[base] cached -> {cache.name}")

    return BaseData(panel, cal, codes, frames, univ_mask,
                    LongPanel(t_idx, j_idx, len(cal), len(codes)), vscale,
                    {"cache": str(cache), "n_codes_all": len(panel.codes("all")),
                     "base_key": key, "instrument_sha256": instrument_sha256})


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
_PROXY_SETS = {
    "liq": ["log_amt"],
    "price": ["log_close"],
    "vol": ["vol20"],
    "style": ["log_amt", "log_close", "vol20"],
    "style_mom": ["log_amt", "log_close", "vol20", "mom20", "mom60", "turn20"],
}


def build_proxies(base: BaseData, names: list[str]) -> np.ndarray:
    f = base.frames
    c = f["close"].to_numpy(dtype=np.float64)
    v = f["volume"].to_numpy(dtype=np.float64)
    amt = c * v * base.volume_scale
    with np.errstate(divide="ignore", invalid="ignore"):
        log_amt = np.log(np.where(amt > 0, amt, np.nan))
        log_close = np.log(np.where(c > 0, c, np.nan))
    r = np.full_like(c, np.nan)
    r[1:] = c[1:] / c[:-1] - 1.0
    vol20 = pd.DataFrame(r).rolling(20, min_periods=10).std().to_numpy()
    mom20 = np.full_like(c, np.nan); mom20[20:] = c[20:] / c[:-20] - 1.0
    mom60 = np.full_like(c, np.nan); mom60[60:] = c[60:] / c[:-60] - 1.0
    turn20 = v / pd.DataFrame(v).rolling(20, min_periods=10).mean().to_numpy() - 1.0
    cache = {"log_amt": log_amt, "log_close": log_close, "vol20": vol20,
             "mom20": mom20, "mom60": mom60, "turn20": turn20}
    cols = [cache[n] for n in names]
    P = np.column_stack([base.long.scatter_wide(x) for x in cols]).astype(np.float32)
    return P


def build_features(base: BaseData, spec: dict, verbose: bool = True, chunk: int = 384):
    """Compute the long design matrix [n_rows, n_features] (raw, un-normalised).

    Codes are processed in column chunks so the transient working set stays
    ~20 MB instead of several GB (a ``w=60`` rolling stack over the whole
    6000-code panel would need ~8 GB).
    """
    key = _hash("feat", base.meta["base_key"], spec.get("vwap"), sorted(spec.get("extra") or []))
    cache = ALPHA_CACHE / f"X_{key}.npy"
    names_file = ALPHA_CACHE / f"X_{key}.names.json"
    if cache.exists() and names_file.exists():
        X = np.load(cache, mmap_mode="r")
        names = json.loads(names_file.read_text(encoding="utf-8"))
        if verbose:
            print(f"[feat] cache hit {cache.name} {X.shape}")
        return X, names

    extra = tuple(spec.get("extra") or [])
    names = npf.feature_names(spec.get("vwap"), extra)
    n_rows, n_feat = base.long.n_rows, len(names)
    X = np.full((n_rows, n_feat), np.nan, dtype=np.float32)

    # reverse map (date, code) -> long row index
    row_of = np.full((base.long.n_dates, base.long.n_codes), -1, dtype=np.int64)
    row_of[base.long.t_idx, base.long.j_idx] = np.arange(n_rows, dtype=np.int64)

    n_codes = len(base.codes)
    for c0 in range(0, n_codes, chunk):
        c1 = min(c0 + chunk, n_codes)
        sub = {k: v.iloc[:, c0:c1] for k, v in base.frames.items()}
        vwap_wide = npf.synthetic_vwap(sub, spec.get("vwap"))
        rows_map = row_of[:, c0:c1]
        valid = rows_map >= 0
        for k, (nm, arr) in enumerate(npf.alpha158(sub, vwap_wide, extra)):
            if nm != names[k]:
                raise RuntimeError(f"feature name mismatch at {k}: {nm} != {names[k]}")
            X[rows_map[valid], k] = np.asarray(arr, dtype=np.float32)[valid]
        if verbose:
            print(f"    codes {c0}-{c1}/{n_codes} done", flush=True)

    ALPHA_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    names_file.write_text(json.dumps(names), encoding="utf-8")
    return X, names


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #
def build_label(base: BaseData, spec: dict) -> np.ndarray:
    """Long label vector.

    With ``signal_lag=1, deal_price='open'`` the signal at *t* is executed at
    ``open(t+1)``.  Holding-period decomposition::

        P&L(t+1)          = open(t+1) -> close(t+1)        [intraday bar]
        P&L(t+1+k)        = close(t+1+k-1) -> close(t+1+k)
        total over h days = open(t+1) -> close(t+1+h-1)

    kind
      ``oc``   : close(t+h)   / open(t+1)   - 1   return from the execution price
                  to the close h trading days later (h=1 -> the intraday
                  execution bar itself).
      ``next`` : close(t+1+h) / close(t+1)  - 1   the h days AFTER the execution
                  day.  ``h=1`` reproduces Qlib's Alpha158 label
                  ``Ref($close,-2)/Ref($close,-1)-1``.
      ``cc``   : close(t+h)   / close(t)    - 1   includes the overnight gap
                  t->t+1, which a ``signal_lag=1`` strategy cannot earn.
      ``oo``   : open(t+1+h)  / open(t+1)   - 1
    """
    c = base.frames["close"].to_numpy(dtype=np.float64)
    o = base.frames["open"].to_numpy(dtype=np.float64)
    h = int(spec.get("horizon", 1))
    kind = spec.get("kind", "next")
    if kind == "oc":
        r = npf.ref(c, -h) / npf.ref(o, -1) - 1.0
    elif kind == "next":
        r = npf.ref(c, -(1 + h)) / npf.ref(c, -1) - 1.0
    elif kind == "cc":
        r = npf.ref(c, -h) / c - 1.0
    elif kind == "oo":
        r = npf.ref(o, -(1 + h)) / npf.ref(o, -1) - 1.0
    else:
        raise ValueError(f"unknown label kind {kind!r}")
    if spec.get("vol_adj"):
        ret = np.full_like(c, np.nan)
        ret[1:] = c[1:] / c[:-1] - 1.0
        vol = pd.DataFrame(ret).rolling(int(spec.get("vol_window", 20)), min_periods=10).std().to_numpy()
        denom = vol * np.sqrt(h)
        r = r / np.where((denom > 0) & np.isfinite(denom), denom, np.nan)
    if spec.get("rank"):
        r = _cs_rank_wide(r)
    if spec.get("winsor_mad") is not None:
        r = _cs_winsor_wide(r, float(spec["winsor_mad"]))
    return base.long.scatter_wide(r).astype(np.float32)


def _cs_rank_wide(a: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a)
    filled = np.where(ok, a, np.inf)
    order = np.argsort(filled, axis=1, kind="stable")
    ranks = np.empty(order.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(a.shape[1], dtype=np.float64), a.shape), axis=1)
    n = ok.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ranks / np.maximum(n - 1, 1) - 0.5
    return np.where(ok, out, np.nan)


def _cs_winsor_wide(a: np.ndarray, n_mad: float) -> np.ndarray:
    med = np.nanmedian(a, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=1, keepdims=True)
    mad = np.where((mad == 0) | ~np.isfinite(mad), np.nan, mad)
    return np.clip(a, med - n_mad * 1.4826 * mad, med + n_mad * 1.4826 * mad)


# --------------------------------------------------------------------------- #
# preprocessing on the long matrix
# --------------------------------------------------------------------------- #
def cs_winsor(X, lp: LongPanel, n_mad: float) -> np.ndarray:
    out = np.empty_like(X)
    for _t, s, e in lp.blocks():
        b = X[s:e].astype(np.float64)
        med = np.nanmedian(b, axis=0, keepdims=True)
        mad = np.nanmedian(np.abs(b - med), axis=0, keepdims=True)
        mad = np.where((mad == 0) | ~np.isfinite(mad), np.nan, mad)
        np.clip(b, med - n_mad * 1.4826 * mad, med + n_mad * 1.4826 * mad, out=b)
        out[s:e] = b
    return out


def cs_zscore(X, lp: LongPanel) -> np.ndarray:
    out = np.empty_like(X)
    for _t, s, e in lp.blocks():
        b = X[s:e].astype(np.float64)
        mu = np.nanmean(b, axis=0, keepdims=True)
        sd = np.nanstd(b, axis=0, keepdims=True)
        sd = np.where((sd == 0) | ~np.isfinite(sd), np.nan, sd)
        out[s:e] = (b - mu) / sd
    return out


def cs_rank(X, lp: LongPanel) -> np.ndarray:
    out = np.full(X.shape, np.nan, dtype=np.float32)
    for _t, s, e in lp.blocks():
        b = X[s:e]
        ok = np.isfinite(b)
        order = np.argsort(np.where(ok, b, np.inf), axis=0, kind="stable")
        ranks = np.empty(order.shape, dtype=np.float64)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(b.shape[0], dtype=np.float64)[:, None], b.shape), axis=0)
        n = ok.sum(axis=0, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = ranks / np.maximum(n - 1, 1) - 0.5
        out[s:e] = np.where(ok, res, np.nan)
    return out


def cs_residualize(X, P, lp: LongPanel, ridge: float = 1e-8) -> np.ndarray:
    out = np.empty_like(X)
    for _t, s, e in lp.blocks():
        Y = X[s:e].astype(np.float64)
        A = P[s:e].astype(np.float64)
        Ynan = ~np.isfinite(Y)
        Aok = np.isfinite(A).all(axis=1)
        if Aok.sum() < A.shape[1] + 3:
            out[s:e] = X[s:e]
            continue
        A1 = np.column_stack([np.ones(int(Aok.sum())), A[Aok]])
        Yf = np.where(Ynan, 0.0, Y)
        Yf[~Aok] = 0.0
        G = A1.T @ A1 + ridge * np.eye(A1.shape[1])
        try:
            beta = np.linalg.solve(G, A1.T @ Yf[Aok])
        except np.linalg.LinAlgError:
            out[s:e] = X[s:e]
            continue
        # NOTE: A1 has only the rows that survived the proxy mask, so the
        # residual must be written back into Yf[Aok], not into the full block.
        R = Yf.copy()
        R[Aok] = Yf[Aok] - A1 @ beta
        R[Ynan] = np.nan
        out[s:e] = R
    return out
