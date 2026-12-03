"""Point-in-time universe construction.

Every rule here is deliberately restricted to information observable at or
before the decision date ``t``.  That means:

* listing age is measured from the instrument's **first observation in the
  panel**, not from a static "listing date" table (which would embed a
  survivorship-free but also possibly wrong date);
* liquidity is a **trailing** median of real CNY turnover;
* price filters use the **raw** (unadjusted) close, because ``close`` in the
  panel is an adjusted series whose level drifts with dividends.

Historical index membership files (``csi300.txt`` etc.) are honoured when
present, but the primary universe for the optimised strategy is the
reproducible liquidity rule below, precisely because historical index
membership is not reliably available for free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ..config import UniverseSpec


def listed_days(close_adj: pd.DataFrame) -> pd.DataFrame:
    """Trailing count of trading days since the instrument first traded.

    0 on the first observed day, 1 on the second, ...  ``NaN`` before listing.
    Uses only past information.
    """
    seen = close_adj.notna().to_numpy()
    counts = np.cumsum(seen, axis=0) - 1
    out = counts.astype(np.float32)
    out[~seen] = np.nan
    return pd.DataFrame(out, index=close_adj.index, columns=close_adj.columns)


def trailing_median(frame: pd.DataFrame, window: int, min_periods: Optional[int] = None) -> pd.DataFrame:
    """Trailing rolling median, inclusive of the current observation."""
    if min_periods is None:
        min_periods = max(5, window // 3)
    return frame.rolling(window=window, min_periods=min_periods).median()


def build_universe_mask(
    close_adj: pd.DataFrame,
    raw_close: pd.DataFrame,
    amount: pd.DataFrame,
    *,
    spec: UniverseSpec = UniverseSpec(),
    base_mask: Optional[pd.DataFrame] = None,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Boolean (date x code) mask of the investable universe at each date.

    Parameters
    ----------
    close_adj : adjusted close (NaN == suspended)
    raw_close : unadjusted close (used for price filters)
    amount : real CNY turnover (``close_adj * volume_adj``)
    spec : rule parameters
    base_mask : optional extra eligibility mask (e.g. index membership)

    Returns
    -------
    DataFrame of bool.  ``True`` == the stock is a candidate on that date.
    ``False``/``NaN`` == excluded.  The result never contains NaN.
    """
    if start is not None or end is not None:
        lo = close_adj.index.searchsorted(pd.Timestamp(start), side="left") if start is not None else 0
        hi = (
            close_adj.index.searchsorted(pd.Timestamp(end), side="right")
            if end is not None
            else len(close_adj.index)
        )
        close_adj = close_adj.iloc[lo:hi]
        raw_close = raw_close.iloc[lo:hi]
        amount = amount.iloc[lo:hi]
        if base_mask is not None:
            base_mask = base_mask.iloc[lo:hi]

    traded = close_adj.notna()
    age = listed_days(close_adj)

    ok = traded.copy()
    ok &= age >= float(spec.min_listed_days)
    if spec.cooldown_days:
        ok &= age >= float(spec.cooldown_days)
    ok &= raw_close >= float(spec.min_raw_price)
    ok &= raw_close <= float(spec.max_raw_price)
    ok &= amount > 0

    if base_mask is not None:
        ok &= base_mask.reindex_like(ok).fillna(False).astype(bool)

    # Liquidity screen: drop the bottom `drop_illiquid_quantile` by trailing
    # median turnover, then take the largest `top_n`.  Both steps are computed
    # per row (per date) from trailing data only.
    liq = trailing_median(amount, spec.liquidity_window)
    liq = liq.where(ok)

    if spec.drop_illiquid_quantile and spec.drop_illiquid_quantile > 0:
        thr = liq.quantile(1.0 - spec.drop_illiquid_quantile, axis=1)
        ok &= liq.ge(thr, axis=0)

    if spec.top_n and spec.top_n > 0:
        liq_ok = liq.where(ok)
        ranks = liq_ok.rank(axis=1, ascending=False, method="first")
        ok &= ranks.le(spec.top_n)

    return ok.fillna(False).astype(bool)


def liquidity_rank(amount: pd.DataFrame, window: int) -> pd.DataFrame:
    """Trailing median turnover, ranked descending across the cross-section.

    Ties broken by instrument column order for determinism.
    """
    liq = trailing_median(amount, window)
    return liq.rank(axis=1, ascending=False, method="first")


def index_membership(panel, market: str, codes: Optional[list] = None) -> pd.DataFrame:
    """Boolean membership mask straight from an ``instruments/<market>.txt`` file."""
    if codes is None:
        codes = panel.codes("all")
    return panel.instruments(market).mask(panel.calendar, codes)
