"""Numpy Alpha158-style feature engine on wide (date x code) float32 frames.

Why not qlib's expression engine: on a 6000 x 6500 panel the qlib expression
engine is orders of magnitude too slow, and we need per-feature control anyway.
This is a *definition-faithful* reimplementation of ``Alpha158DL`` (see
``qlib/contrib/data/loader.py``) with the same rolling-window semantics qlib uses
(``min_periods=1``, NaN skipped).  It is validated against qlib's own Alpha158
output in ``experiments/alpha_lab/_scripts/check_fset_parity.py``.

Only point-in-time operators are used: ``ref`` looks *backwards*; forward
references are never used except inside :func:`make_label`.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

WINDOWS = (5, 10, 20, 30, 60)
EPS = 1e-12


# --------------------------------------------------------------------------- #
# primitives (all point-in-time)
# --------------------------------------------------------------------------- #
def ref(x: np.ndarray, d: int) -> np.ndarray:
    """Value ``d`` days ago (qlib ``Ref($x, d)``); NaN-filled, no wraparound."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if d == 0:
        return np.array(x, dtype=np.float64, copy=True)
    if d > 0:
        if d < x.shape[0]:
            out[d:] = x[:-d]
    else:
        d = -d
        if d < x.shape[0]:
            out[:-d] = x[d:]
    return out


def _roll(x: np.ndarray, w: int, how: str) -> np.ndarray:
    df = pd.DataFrame(x) if not isinstance(x, pd.DataFrame) else x
    r = df.rolling(w, min_periods=1)
    if how == "mean":
        return r.mean().to_numpy(dtype=np.float64)
    if how == "sum":
        return r.sum().to_numpy(dtype=np.float64)
    if how == "std":
        return r.std(ddof=1).to_numpy(dtype=np.float64)
    if how == "max":
        return r.max().to_numpy(dtype=np.float64)
    if how == "min":
        return r.min().to_numpy(dtype=np.float64)
    if how == "quantile0.8":
        return r.quantile(0.8).to_numpy(dtype=np.float64)
    if how == "quantile0.2":
        return r.quantile(0.2).to_numpy(dtype=np.float64)
    raise ValueError(how)


def rmean(x, w):
    return _roll(x, w, "mean")


def rsum(x, w):
    return _roll(x, w, "sum")


def rstd(x, w):
    return _roll(x, w, "std")


def rmax(x, w):
    return _roll(x, w, "max")


def rmin(x, w):
    return _roll(x, w, "min")


def _roll_stack(x: np.ndarray, w: int) -> np.ndarray:
    """[w, T, N] stack with stack[k] = x shifted by k (k = age, 0 = current).

    Only used by callers that explicitly need the full stack; prefer the
    streaming equivalents below, which avoid the ``w * T * N`` allocation.
    """
    out = np.full((w,) + x.shape, np.nan, dtype=np.float64)
    for k in range(w):
        out[k] = ref(x, k)
    return out


def rrank(x: np.ndarray, w: int) -> np.ndarray:
    """Percentile of the current value inside the trailing window (qlib Rank).

    Streaming (no ``[w, T, N]`` stack): memory is O(T*N), not O(w*T*N).
    """
    cur = np.asarray(x, dtype=np.float64)
    less = np.zeros(cur.shape, dtype=np.float64)
    cnt = np.zeros(cur.shape, dtype=np.float64)
    for k in range(w):
        v = ref(x, k)
        vok = np.isfinite(v)
        less += np.where(vok, (v < cur).astype(np.float64), 0.0)
        cnt += vok
    denom = np.where(cnt > 1, cnt - 1, np.nan)
    out = less / denom
    return np.where(np.isfinite(cur), out, np.nan)


def rargmax(x: np.ndarray, w: int) -> np.ndarray:
    """1-based position (from the OLDEST element) of the first window maximum."""
    best = np.full(x.shape, -np.inf, dtype=np.float64)
    arg = np.full(x.shape, np.nan, dtype=np.float64)
    for k in range(w - 1, -1, -1):  # oldest first -> ties keep the oldest
        val = ref(x, k)
        upd = val > best
        best = np.where(upd, val, best)
        arg = np.where(upd, float(k), arg)
    out = np.where(np.isfinite(best), w - arg, np.nan)
    return out


def rargmin(x: np.ndarray, w: int) -> np.ndarray:
    best = np.full(x.shape, np.inf, dtype=np.float64)
    arg = np.full(x.shape, np.nan, dtype=np.float64)
    for k in range(w - 1, -1, -1):
        val = ref(x, k)
        upd = val < best
        best = np.where(upd, val, best)
        arg = np.where(upd, float(k), arg)
    out = np.where(np.isfinite(best), w - arg, np.nan)
    return out


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    return rsum(x, w)


def rols_regression(y: np.ndarray, w: int):
    """Rolling OLS of y on j=0..w-1.  Returns (slope, r2, residual_at_last)."""
    ones = np.ones(y.shape, dtype=np.float64)
    valid = np.isfinite(y)
    y0 = np.where(valid, y, 0.0)
    n = rsum(valid.astype(np.float64), w)
    Sy = rsum(y0, w)
    Syy = rsum(y0 * y0, w)
    # Sxy = sum_j j * y_j over the trailing window, computed with shifted weights
    Sxy = np.zeros(y.shape, dtype=np.float64)
    for k in range(w):  # k = age; chronological index j = w-1-k
        Sxy += (w - 1 - k) * np.where(np.isfinite(ref(y, k)), ref(y, k), 0.0)
    Sxn = np.zeros(y.shape, dtype=np.float64)
    Sxxn = np.zeros(y.shape, dtype=np.float64)
    for k in range(w):
        j = w - 1 - k
        v = np.isfinite(ref(y, k))
        Sxn += j * v
        Sxxn += j * j * v
    Sx = Sxn
    Sxx = Sxxn
    denom = n * Sxx - Sx * Sx
    denom = np.where((np.abs(denom) < 1e-12) | ~np.isfinite(denom), np.nan, denom)
    slope = (n * Sxy - Sx * Sy) / denom
    intercept = (Sy - slope * Sx) / np.where(n > 0, n, np.nan)
    x_last = np.where(n > 0, n - 1.0, np.nan)  # chronological index of the newest point
    y_last = ref(y, 0)
    resid = y_last - (intercept + slope * x_last)
    ss_tot = n * Syy - Sy * Sy
    ss_res = n * Syy - 2 * slope * Sxy - 2 * intercept * Sy + n * intercept**2 + 2 * intercept * slope * Sx + slope**2 * Sxx
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1.0 - ss_res / np.where(np.abs(ss_tot) < 1e-12, np.nan, ss_tot)
    slope = np.where(n >= 2, slope, np.nan)
    r2 = np.where(n >= 2, r2, np.nan)
    resid = np.where(n >= 2, resid, np.nan)
    return slope, r2, resid


def rcorr(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    va, vb = np.isfinite(a), np.isfinite(b)
    ok = (va & vb).astype(np.float64)
    a0 = np.where(va & vb, a, 0.0)
    b0 = np.where(va & vb, b, 0.0)
    n = rsum(ok, w)
    Sa, Sb = rsum(a0, w), rsum(b0, w)
    Saa, Sbb, Sab = rsum(a0 * a0, w), rsum(b0 * b0, w), rsum(a0 * b0, w)
    num = n * Sab - Sa * Sb
    d1 = n * Saa - Sa * Sa
    d2 = n * Sbb - Sb * Sb
    den = np.sqrt(np.where(d1 > 0, d1, np.nan) * np.where(d2 > 0, d2, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    # qlib explicitly NaNs out windows whose std is ~0
    out = np.where(np.isclose(d1, 0, atol=2e-5) | np.isclose(d2, 0, atol=2e-5), np.nan, out)
    return out


def _gt(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.where(ok, (a > b).astype(np.float64), np.nan)


def _lt(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.where(ok, (a < b).astype(np.float64), np.nan)


def _abs(a):
    return np.where(np.isfinite(a), np.abs(a), np.nan)


def _greater(a, b):
    return np.where(np.isfinite(a), np.where(np.isfinite(b), np.maximum(a, b), a), b)


def _lesser(a, b):
    return np.where(np.isfinite(a), np.where(np.isfinite(b), np.minimum(a, b), a), b)


# --------------------------------------------------------------------------- #
# Alpha158 generator
# --------------------------------------------------------------------------- #
def alpha158(frames: dict, vwap: np.ndarray, extra: tuple[str, ...] = ()) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(name, [T, N] float32 array)`` for every Alpha158 column."""
    o = frames["open"].astype(np.float64)
    h = frames["high"].astype(np.float64)
    lo = frames["low"].astype(np.float64)
    c = frames["close"].astype(np.float64)
    v = frames["volume"].astype(np.float64)

    def y(name, arr):
        return name, np.asarray(arr, dtype=np.float32)

    # ---- kbar (9) ----
    yield y("KMID", (c - o) / o)
    yield y("KLEN", (h - lo) / o)
    yield y("KMID2", (c - o) / (h - lo + EPS))
    yield y("KUP", (h - _greater(o, c)) / o)
    yield y("KUP2", (h - _greater(o, c)) / (h - lo + EPS))
    yield y("KLOW", (_lesser(o, c) - lo) / o)
    yield y("KLOW2", (_lesser(o, c) - lo) / (h - lo + EPS))
    yield y("KSFT", (2 * c - h - lo) / o)
    yield y("KSFT2", (2 * c - h - lo) / (h - lo + EPS))

    # ---- raw price (4) ----
    yield y("OPEN0", o / c)
    yield y("HIGH0", h / c)
    yield y("LOW0", lo / c)
    yield y("VWAP0", vwap / c)

    lv = np.log(v + 1.0)
    r1 = c / ref(c, 1) - 1.0
    vr1 = v / ref(v, 1) + 1.0
    iv = np.log(vr1)
    d1 = c - ref(c, 1)
    ad1 = _abs(d1)
    vd1 = v - ref(v, 1)
    avd1 = _abs(vd1)
    wv = _abs(r1) * v
    up_c = _gt(c, ref(c, 1))
    dn_c = _lt(c, ref(c, 1))
    up_v = _gt(v, ref(v, 1))
    dn_v = _lt(v, ref(v, 1))

    for w in WINDOWS:
        yield y(f"ROC{w}", ref(c, w) / c)
        yield y(f"MA{w}", rmean(c, w) / c)
        yield y(f"STD{w}", rstd(c, w) / c)
        slope, r2, resid = rols_regression(c, w)
        yield y(f"BETA{w}", slope / c)
        yield y(f"RSQR{w}", r2)
        yield y(f"RESI{w}", resid / c)
        yield y(f"MAX{w}", rmax(h, w) / c)
        yield y(f"MIN{w}", rmin(lo, w) / c)
        yield y(f"QTLU{w}", _roll(c, w, "quantile0.8") / c)
        yield y(f"QTLD{w}", _roll(c, w, "quantile0.2") / c)
        yield y(f"RANK{w}", rrank(c, w))
        mx, mn = rmax(h, w), rmin(lo, w)
        yield y(f"RSV{w}", (c - mn) / (mx - mn + EPS))
        yield y(f"IMAX{w}", rargmax(h, w) / w)
        yield y(f"IMIN{w}", rargmin(lo, w) / w)
        yield y(f"IMXD{w}", (rargmax(h, w) - rargmin(lo, w)) / w)
        yield y(f"CORR{w}", rcorr(c, lv, w))
        yield y(f"CORD{w}", rcorr(c / ref(c, 1), iv, w))
        yield y(f"CNTP{w}", rmean(up_c, w))
        yield y(f"CNTN{w}", rmean(dn_c, w))
        yield y(f"CNTD{w}", rmean(up_c, w) - rmean(dn_c, w))
        sabs = rsum(ad1, w) + EPS
        sup = rsum(_where_pos(d1), w)
        sdn = rsum(_where_pos(-d1), w)
        yield y(f"SUMP{w}", sup / sabs)
        yield y(f"SUMN{w}", sdn / sabs)
        yield y(f"SUMD{w}", (sup - sdn) / sabs)
        yield y(f"VMA{w}", rmean(v, w) / (v + EPS))
        yield y(f"VSTD{w}", rstd(v, w) / (v + EPS))
        yield y(f"WVMA{w}", rstd(wv, w) / (rmean(wv, w) + EPS))
        vabs = rsum(avd1, w) + EPS
        vup = rsum(_where_pos(vd1), w)
        vdn = rsum(_where_pos(-vd1), w)
        yield y(f"VSUMP{w}", vup / vabs)
        yield y(f"VSUMN{w}", vdn / vabs)
        yield y(f"VSUMD{w}", (vup - vdn) / vabs)

    # ---- extra blocks ----
    amt = c * v
    lamt = np.log(np.where(amt > 0, amt, np.nan) + 1.0)
    if "liquidity" in extra:
        yield y("LIQ_LOGAMT", lamt)
        yield y("LIQ_TREND20", lamt / rmean(lamt, 20) - 1.0)
        yield y("LIQ_TREND60", lamt / rmean(lamt, 60) - 1.0)
        yield y("LIQ_STD20", rstd(lamt, 20))
        yield y("LIQ_AMIHUD20", rmean(_abs(r1) / (amt + EPS), 20) * 1e8)
        yield y("LIQ_VOLRATIO", rmean(v, 5) / (rmean(v, 20) + EPS) - 1.0)
    if "range" in extra:
        rng = (h - lo) / c
        yield y("RANGE_MA20", rmean(rng, 20))
        yield y("RANGE_MA60", rmean(rng, 60))
        yield y("RANGE_STD20", rstd(rng, 20))
        yield y("RANGE_RATIO", rmean(rng, 5) / (rmean(rng, 60) + EPS))
    if "longmom" in extra:
        yield y("MOM120", ref(c, 120) / c - 1.0)
        yield y("MOM250", ref(c, 250) / c - 1.0)
        yield y("HIGH250", rmax(h, 250) / c - 1.0)
        yield y("LOW250", rmin(lo, 250) / c - 1.0)
        yield y("STD120", rstd(c, 120) / c)


def _where_pos(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), np.where(x > 0, x, 0.0), np.nan)


EXTRA_BLOCKS = ("liquidity", "range", "longmom")


def feature_names(vwap_source: str, extra: tuple[str, ...] = ()) -> list[str]:
    names = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2",
             "OPEN0", "HIGH0", "LOW0", "VWAP0"]
    ops = ["ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD", "RANK",
           "RSV", "IMAX", "IMIN", "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD",
           "SUMP", "SUMN", "SUMD", "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD"]
    for w in WINDOWS:
        names += [f"{op}{w}" for op in ops]
    if "liquidity" in extra:
        names += ["LIQ_LOGAMT", "LIQ_TREND20", "LIQ_TREND60", "LIQ_STD20", "LIQ_AMIHUD20", "LIQ_VOLRATIO"]
    if "range" in extra:
        names += ["RANGE_MA20", "RANGE_MA60", "RANGE_STD20", "RANGE_RATIO"]
    if "longmom" in extra:
        names += ["MOM120", "MOM250", "HIGH250", "LOW250", "STD120"]
    return names


def synthetic_vwap(frames: dict, how: str | None) -> np.ndarray:
    """VWAP source for Alpha158's 31 vwap columns.

    ``real`` uses the panel's own ``vwap`` field (present in ``cn_data_v2`` and
    verified to satisfy ``vwap == amount*10/volume`` to float32 precision, and to
    lie inside ``[low, high]``).  The legacy ``cn_data`` dump has **no**
    ``vwap.day.bin`` at all, so those 31 columns are dead there -- ``None`` keeps
    them dead (the true baseline) while ``hlc3``/``ohlc4``/``hl2`` substitute a
    price proxy.
    """
    c = frames["close"].to_numpy(dtype=np.float64)
    if how == "real":
        if "vwap" not in frames:
            raise KeyError("vwap='real' requested but the frames carry no 'vwap' field")
        return frames["vwap"].to_numpy(dtype=np.float64)
    o, h, lo = (frames[k].to_numpy(dtype=np.float64) for k in ("open", "high", "low"))
    if how in (None, "none", "dead"):
        return np.full(c.shape, np.nan, dtype=np.float64)
    if how == "hlc3":
        return (h + lo + c) / 3.0
    if how == "ohlc4":
        return (o + h + lo + c) / 4.0
    if how == "hl2":
        return (h + lo) / 2.0
    raise ValueError(f"unknown vwap source {how!r}")
