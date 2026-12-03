"""Global configuration for the quantlab evaluation core.

All experiments in this project MUST use these constants so that results are
directly comparable.  Changing a value here invalidates every number produced
before the change -- record it in the experiment config.

Data convention (verified numerically against Eastmoney in 2026-09)
-------------------------------------------------------------------
Qlib stores *adjusted* prices in ``close.day.bin``::

    adj_price = raw_price * factor
    factor    = adj_close / raw_close
    raw_price = $close / $factor

and stores *turnover-preserving* volume::

    volume_stored = raw_shares / factor

so that ``close_stored * volume_stored == raw_price * raw_shares`` == real CNY
turnover.  This identity is exact and is used as a data sanity check.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

WORKSPACE = Path(os.environ.get("QUANTLAB_WORKSPACE", r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"))

# Legacy Qlib sample dump: 2005-01-01 .. 2020-09-25, 3875 instruments.
DATA_LEGACY = WORKSPACE / "data" / "qlib" / "cn_data"
# Fresh dump built by tools/dataset: 1999.. .. 2026-09-29.
DATA_V2 = WORKSPACE / "data" / "qlib" / "cn_data_v2"

EXPERIMENTS = WORKSPACE / "experiments"

# --------------------------------------------------------------------------
# Trading calendar / frequency
# --------------------------------------------------------------------------

FREQ = "day"

# --------------------------------------------------------------------------
# Cost model  (A-share, retail-institutional blend; deliberately pessimistic)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """Transaction cost parameters.

    ``buy_cost`` / ``sell_cost`` are proportional rates applied to notional.
    ``min_cost`` is a per-order floor in CNY (brokerage minimum).
    ``slippage_bps`` is applied against the trader on both sides and models
    the gap between the decision price and the realised fill.
    ``stamp_duty`` is already included in ``sell_cost`` by convention: the
    sell rate 0.15% = 0.05% commission + 0.10% stamp duty.  We keep it as one
    number for comparability with the existing Qlib baseline, but expose
    ``stamp_duty`` separately so sensitivity analysis can split it.
    """

    buy_cost: float = 0.0005
    sell_cost: float = 0.0015
    min_cost: float = 5.0
    slippage_bps: float = 5.0
    stamp_duty: float = 0.0010  # informational; included in sell_cost above

    def scaled(self, k: float) -> "CostModel":
        """Return a copy with proportional costs scaled by ``k`` (sensitivity runs)."""
        return CostModel(
            buy_cost=self.buy_cost * k,
            sell_cost=self.sell_cost * k,
            min_cost=self.min_cost,
            slippage_bps=self.slippage_bps * k,
            stamp_duty=self.stamp_duty * k,
        )


DEFAULT_COST = CostModel()

# --------------------------------------------------------------------------
# Price limits by board
# --------------------------------------------------------------------------
# Chinese A-share daily price limits are board dependent.  Applying a single
# 10% threshold (Qlib's default) is wrong for ChiNext/STAR since 2019-2020.

LIMIT_MAIN = 0.10          # SH 60xxxx, SZ 00xxxx
LIMIT_GROWTH = 0.20        # SZ 30xxxx since 2020-08-24, SH 688xxx since 2019-07-22
LIMIT_ST = 0.05            # ST / *ST names (approximate; no historical name data)
LIMIT_NEW_LISTING_DAYS = 1 # first trading day has no effective limit

# Newly listed stocks are not tradeable by the strategy for this many calendar
# days after their first observation (sub-new-stock speculation is a known
# source of unrealistic backtest alpha).
NEW_LISTING_COOLDOWN_DAYS = 60

# ChiNext moved from 10% to 20% on 2020-08-24; STAR board launched 2019-07-22
# with 20% from the start.
CHINEXT_20PCT_FROM = "2020-08-24"
STAR_BOARD_PREFIX = "688"


def board_of(code: str) -> str:
    """Classify an instrument code into a board label."""
    c = code.upper()
    body = c[2:] if c[:2] in ("SH", "SZ", "BJ") else c
    if c.startswith("SH") and body.startswith("688"):
        return "STAR"
    if c.startswith("SZ") and body.startswith("30"):
        return "CHINEXT"
    if c.startswith("BJ") or (c.startswith("SZ") and body.startswith("8")):
        return "BJ"
    if not is_stock_code(c):
        return "INDEX"
    return "MAIN"


_STOCK_PATTERNS = (
    r"^SH(60|68)\d{4}$",   # Shanghai main board / STAR
    r"^SZ(00|30)\d{4}$",   # Shenzhen main board / ChiNext
    r"^BJ\d{6}$",          # Beijing Stock Exchange
)


def is_stock_code(code: str) -> bool:
    """True for tradable A-share equities, False for indices and other series.

    The shipped dataset mixes six **index** series into ``instruments/all.txt``
    (``SH000300`` CSI300, ``SH000852`` CSI1000, ``SH000905`` CSI500,
    ``SH000906`` CSI800, ``SH000985`` CSI All-Share, ``SZ399300``).  They are
    useful as benchmarks but must never enter a stock cross-section: their
    ``factor`` is a meaningless constant and their price level is an index
    point, so one stray index can dominate any cross-sectional ranking.

    Note the exchange prefix matters: ``SH000001`` is the SSE Composite index
    while ``SZ000001`` is Ping An Bank.
    """
    import re

    c = code.upper()
    return any(re.match(p, c) for p in _STOCK_PATTERNS)


def is_bj_code(code: str) -> bool:
    """True for Beijing Stock Exchange instruments."""
    return code.upper().startswith("BJ") or code.upper().startswith("920")


# Index series shipped in ``instruments/all.txt``, verified against two external
# sources (Eastmoney and baostock).
BENCHMARK_CANDIDATES = ("SH000300", "SZ399300", "SH000905", "SH000906", "SH000852")

# ``SH000985`` (CSI All-Share) is present in the dataset but is NOT usable as a
# benchmark: it is missing 661 trading days, including a continuous ~11-month gap
# from 2019-07-10 to 2020-06-04, and it stops at 2026-07-06 even though the index
# is still published.
BROKEN_INDEX_SERIES = ("SH000985",)


def benchmark_code(prefer: str = "SH000300") -> str:
    """Return a *validated* benchmark code.

    Earlier versions advertised a fallback to the CSI All-Share index; that was
    never implemented, and the intended fallback (``SH000985``) is precisely the
    one series that is unusable.  Raise instead of silently returning something
    unverified.

    Note the shipped index series are **normalised** (``level = raw / D`` with the
    first day set to 1.0), so *returns* are correct but absolute index points are
    not the published values.
    """
    if prefer in BROKEN_INDEX_SERIES:
        raise ValueError(
            f"{prefer} is present but unusable as a benchmark (661 missing trading "
            f"days incl. an 11-month gap in 2019-2020). Use SH000300."
        )
    if prefer not in BENCHMARK_CANDIDATES:
        raise ValueError(f"unknown benchmark {prefer!r}; known good: {BENCHMARK_CANDIDATES}")
    return prefer


def limit_threshold(code: str, ts) -> float:
    """Daily price limit for ``code`` on timestamp ``ts``.

    Returns a *fraction* (0.10 == +/-10%).
    """
    import pandas as pd  # local import keeps module import light

    b = board_of(code)
    ts = pd.Timestamp(ts)
    if b == "STAR":
        return LIMIT_GROWTH
    if b == "CHINEXT":
        return LIMIT_GROWTH if ts >= pd.Timestamp(CHINEXT_20PCT_FROM) else LIMIT_MAIN
    if b == "BJ":
        return 0.30
    return LIMIT_MAIN


# --------------------------------------------------------------------------
# Default universe / portfolio parameters
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class UniverseSpec:
    """Point-in-time universe rule.

    Every filter uses information available at or before ``t`` only.
    """

    min_listed_days: int = 250
    min_raw_price: float = 1.0
    max_raw_price: float = 1e6
    liquidity_window: int = 60
    drop_illiquid_quantile: float = 0.30
    top_n: int = 300
    cooldown_days: int = NEW_LISTING_COOLDOWN_DAYS


@dataclass(frozen=True)
class PortfolioSpec:
    top_k: int = 50
    n_drop: int = 5
    max_weight: float = 0.05
    participation_limit: float = 0.10  # max fraction of a day's real turnover
    signal_lag: int = 1                # decide on t, trade on t+signal_lag
    deal_price: str = "open"           # "open" | "close"
    risk_degree: float = 0.95          # fraction of available cash deployed on buys
    rebalance_mode: str = "set_change"  # "set_change" | "target_weights"


DEFAULT_UNIVERSE = UniverseSpec()
DEFAULT_PORTFOLIO = PortfolioSpec()

# --------------------------------------------------------------------------
# Label defaults
# --------------------------------------------------------------------------

DEFAULT_LABEL_HORIZON = 1   # in trading days (T+1 open -> T+1+h open by default)
DEFAULT_EMBARGO_DAYS = 5    # purge/embargo gap between train and valid/test

# --------------------------------------------------------------------------
# Risk-free rate for Sharpe (annualised, CNY)
# --------------------------------------------------------------------------

RISK_FREE_RATE = 0.02
TRADING_DAYS_PER_YEAR = 243  # A-share average; recomputed from calendar when possible
