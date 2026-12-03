"""Portfolio weight functions for ``quantlab.core.backtest``.

``WeightFn = (date_index, scores, eligible, held, nav) -> {code_index: weight}``.

Two families, and the distinction matters for interpretation:

* ``set_change`` (core default, Qlib-faithful): existing positions are never
  resized, so the weight *values* are irrelevant -- only the target **set**
  matters.  Weight-scheme experiments are therefore no-ops in this mode; that is
  exactly why the baseline uses it.
* ``target_weights``: the portfolio is driven to the target weights every day.
  Weight schemes and caps become meaningful, and turnover rises -- reported
  honestly rather than hidden.
"""

from __future__ import annotations

import numpy as np

from ..core.backtest import topk_dropout_weights


def _top_idx(scores: np.ndarray, elig: np.ndarray, k: int) -> np.ndarray:
    cand = np.flatnonzero(elig & np.isfinite(scores))
    if cand.size == 0:
        return cand
    return cand[np.argsort(-scores[cand], kind="stable")][: min(k, cand.size)]


def make_weight_fn(spec: dict, ctx: dict | None = None):
    kind = spec.get("weight_fn", "topk_dropout")
    ctx = ctx or {}
    top_k = int(spec.get("top_k", 50))
    n_drop = int(spec.get("n_drop", 5))
    max_weight = spec.get("max_weight")
    buffer = int(spec.get("buffer", 0) or 0)

    if kind == "topk_dropout":
        def fn(i, scores, elig, held, nav):
            return topk_dropout_weights(scores, elig, held, top_k=top_k, n_drop=n_drop, max_weight=max_weight)

        return fn

    if kind == "topk_buffered":
        # Sell only once a name leaves the top (top_k + buffer); this is the
        # standard turnover-reduction trick and needs no extra state because the
        # engine always passes the current holding set.
        def fn(i, scores, elig, held, nav):
            keep_zone = set(_top_idx(scores, elig, top_k + buffer).tolist())
            keep = [j for j in held if j in keep_zone]
            need = max(0, top_k - len(keep))
            fresh = [j for j in _top_idx(scores, elig, top_k + buffer + n_drop + len(held)).tolist()
                     if j not in keep_zone][:need]
            final = keep + fresh
            if not final:
                final = _top_idx(scores, elig, top_k).tolist()
            if not final:
                return {}
            w = 1.0 / len(final)
            if max_weight is not None:
                w = min(w, max_weight)
            return {int(j): float(w) for j in final}

        return fn

    if kind in ("topk_invvol", "topk_softmax", "topk_equal_target", "topk_score_target"):
        vol = ctx.get("vol")
        temp = float(spec.get("softmax_temp", 1.0))
        floor = float(spec.get("vol_floor_pct", 10.0))

        def fn(i, scores, elig, held, nav):
            sel = _top_idx(scores, elig, top_k)
            if sel.size == 0:
                return {}
            s = scores[sel].astype(np.float64)
            if kind == "topk_equal_target" or vol is None:
                w = np.ones(sel.size)
            elif kind == "topk_softmax" or kind == "topk_score_target":
                z = s - np.nanmax(s)
                w = np.exp(z / max(temp, 1e-6))
            else:
                v = np.asarray(vol[i])[sel].astype(np.float64)
                v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
                med = np.nanmedian(v) if np.isfinite(v).any() else 1.0
                v = np.where(np.isfinite(v), v, med)
                lo = np.nanpercentile(v, floor) if v.size > 2 else 0.0
                w = 1.0 / np.maximum(v, max(lo, 1e-9))
            w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
            if w.sum() <= 0:
                w = np.ones(sel.size)
            w = w / w.sum()
            if max_weight is not None:
                w = np.minimum(w, float(max_weight))
            out = {int(j): float(x) for j, x in zip(sel.tolist(), w) if x > 0}
            return out

        return fn

    raise ValueError(f"unknown weight_fn {kind!r}")


def trailing_vol(frames: dict, window: int = 20) -> np.ndarray:
    """Trailing realised vol of daily close-to-close returns, [T, N] float32."""
    c = frames["close"].to_numpy(dtype=np.float64)
    r = np.full_like(c, np.nan)
    r[1:] = c[1:] / c[:-1] - 1.0
    import pandas as pd

    v = pd.DataFrame(r).rolling(window, min_periods=max(5, window // 2)).std().to_numpy()
    return v.astype(np.float32)
