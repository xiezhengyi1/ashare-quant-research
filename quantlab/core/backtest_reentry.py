"""Research copy with optional bounded recovery; backtest_actions.py remains frozen.

This version transfers merger entitlements on their documented tradable date.
Until then the old holding keeps its last quoted mark. Fractional entitlements
follow this engine's adjusted-share approximation, not a broker allocation ledger.

Execution conventions (deliberately conservative and explicit)
-------------------------------------------------------------
* The signal for date ``t`` is built from information available at the close of
  ``t`` (enforced by the caller / by :mod:`quantlab.core.cv`).
* Orders are executed at the ``deal_price`` of ``t + signal_lag`` -- by default
  the **next open**.  Trading on the same close that produced the signal is not
  possible in reality and is explicitly not supported.
* Trading requires a valid quote at the selected execution time.
* A stock that is limit-up at execution cannot be **bought**; limit-down cannot
  be **sold**.  Thresholds are board specific (10% main board, 20% ChiNext from
  2020-08-24 and STAR, 30% Beijing) instead of Qlib's single 9.5% rule.
* Long gaps in quotations are written down after ``delist_confirm_days`` at
  ``delist_recovery_rate``. This is a valuation assumption, not proof of delisting.
* Order capacity uses ``participation_limit`` of the previous session's CNY
  turnover. This is an order-size proxy, not measured opening-auction liquidity.
* Share lots are rounded to ``trade_unit`` (100 shares) using the adjustment
  factor, exactly as Qlib does.

Prices are used in the panel's adjusted space.  Because
``adj_price * adj_shares == raw_price * raw_shares``, portfolio value in CNY is
correct; the factor is only needed to round lots and to size against turnover.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from ..config import CostModel, DEFAULT_COST, DEFAULT_PORTFOLIO, PortfolioSpec, board_of, limit_threshold
from .corporate_actions import ShareConversion, prepare_conversions

WeightFn = Callable[[int, np.ndarray, np.ndarray, Set[int], float], Dict[int, float]]
"""``(date_index, scores, eligible_mask, held_indices, nav) -> {code_index: weight}``"""


@dataclass
class BacktestConfig:
    spec: PortfolioSpec = DEFAULT_PORTFOLIO
    cost: CostModel = DEFAULT_COST
    initial_cash: float = 1e8
    trade_unit: int = 100
    limit_buffer: float = 0.005       # |change| >= limit - buffer  =>  at the limit
    # Delisting model.
    #
    # A stock that simply stops printing cannot be sold (`tradable` requires a
    # real close), so without an explicit rule it sits on the books at its last
    # price forever and contributes exactly 0% -- which is far too kind, because
    # A-share delistings recover little.
    #
    # We therefore confirm a delisting only after ``delist_confirm_days``
    # trading days with no data at all, and then write the position down to
    # ``last_price * delist_recovery_rate``.  The threshold is deliberately long:
    # measured on this dataset 37.8% / 26.8% / 10.1% / 2.3% of stocks have a
    # mid-life gap longer than 20 / 60 / 120 / 250 days, so anything short
    # confuses ordinary suspensions with delistings.  ``None`` disables the rule
    # (which is what Qlib does, and is needed to reproduce it).
    delist_confirm_days: Optional[int] = 250
    delist_recovery_rate: float = 0.0
    # NOTE: an earlier version used a horizon applied to the *forward-filled*
    # valuation price, which made the branch unreachable dead code.  The rule
    # now keys off the raw (unfilled) close.
    enforce_capacity: bool = True
    enforce_weight_limit: bool = False  # check at every execution quote, including non-rebalance days
    drawdown_limits: Optional[tuple[float, float]] = None  # latched half exposure, then exit/pause
    resume_after_flat_sessions: Optional[int] = None
    rebalance_every: int = 1
    min_names: int = 1


@dataclass
class BacktestResult:
    nav: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    cost: pd.Series
    weights: pd.DataFrame
    n_holdings: pd.Series
    blocked_buys: pd.Series
    blocked_sells: pd.Series
    writeoff_loss: pd.Series
    cash: pd.Series
    trades: pd.DataFrame
    drawdown_state: pd.Series
    decision_drawdown: pd.Series
    benchmark: Optional[pd.Series] = None
    meta: Dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------
# portfolio constructors
# --------------------------------------------------------------------------

def topk_dropout_weights(
    scores: np.ndarray,
    eligible: np.ndarray,
    held: Set[int],
    *,
    top_k: int,
    n_drop: int,
    max_weight: Optional[float] = None,
) -> Dict[int, float]:
    """Qlib's ``TopkDropoutStrategy`` buy/sell rule, over integer indices.

    Faithful reimplementation of ``qlib/contrib/strategy/signal_strategy.py``::

        last  = holdings, sorted by score descending
        today = top (n_drop + top_k - len(last)) names that are NOT held
        comb  = last + today, re-sorted by score descending
        sell  = last ∩ (bottom n_drop of comb)
        buy   = today[: len(sell) + top_k - len(last)]

    The initial build therefore fills **all** ``top_k`` slots (when ``last`` is
    empty, ``len(sell) + top_k - len(last) == top_k``), while a steady-state day
    replaces at most ``n_drop`` names.  Building ``comb`` before choosing what to
    sell is what stops the strategy from selling a high-score name to buy a
    lower-score one.

    Weighting is equal weight ``1/K``, optionally capped at ``max_weight``.  The
    cap is a *concentration* constraint: if ``1/K > max_weight`` the residual is
    held in cash rather than spread over the remaining names.  Choose
    ``max_weight`` so that ``1/top_k <= max_weight`` (e.g. ``0.05`` for
    ``top_k >= 20``) to stay fully invested.
    """
    cand = np.flatnonzero(eligible & np.isfinite(scores))
    if cand.size == 0 and not held:
        return {}
    if cand.size == 0:
        # keep what we have rather than dumping everything on a data gap
        cand = np.array(sorted(held), dtype=np.int64)
        if cand.size == 0:
            return {}

    order = cand[np.argsort(-scores[cand], kind="stable")]
    order_set = set(order.tolist())
    # a held name with no usable score cannot be ranked; treat it as sellable last
    held_sorted = sorted(held, key=lambda i: (-scores[i] if np.isfinite(scores[i]) else np.inf))
    n_last = len(held_sorted)

    n_today = max(0, n_drop + top_k - n_last)
    pool = [i for i in order.tolist() if i not in held][:n_today]

    comb = sorted(held_sorted + pool, key=lambda i: (-scores[i] if np.isfinite(scores[i]) else np.inf))
    bottom = set(comb[-n_drop:]) if n_drop > 0 and comb else set()
    sell = {i for i in held_sorted if i in bottom}
    keep = [i for i in held_sorted if i not in sell]

    n_buy = len(sell) + top_k - n_last
    buy = [i for i in pool if i not in set(keep)][: max(0, n_buy)]

    final = keep + buy
    if not final:
        return {}
    w = 1.0 / len(final)
    if max_weight is not None:
        w = min(w, max_weight)
    return {int(i): float(w) for i in final}


def equal_weight_weights(
    scores: np.ndarray, eligible: np.ndarray, held: Set[int], *, top_k: int, **_kw
) -> Dict[int, float]:
    cand = np.flatnonzero(eligible & np.isfinite(scores))
    if cand.size == 0:
        return {}
    order = cand[np.argsort(-scores[cand], kind="stable")][: min(top_k, cand.size)]
    w = 1.0 / order.size
    return {int(i): float(w) for i in order.tolist()}


def make_topk_dropout(spec: PortfolioSpec) -> WeightFn:
    def fn(date_index, scores, eligible, held, nav):
        return topk_dropout_weights(
            scores, eligible, held, top_k=spec.top_k, n_drop=spec.n_drop, max_weight=spec.max_weight
        )

    return fn


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------

def _limit_matrices(
    change: pd.DataFrame, calendar: pd.DatetimeIndex, codes: Sequence[str], buffer: float
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute board-aware limit-up / limit-down boolean matrices."""
    thresholds = np.empty((len(calendar), len(codes)), dtype=np.float32)
    for j, c in enumerate(codes):
        b = board_of(c)
        if b == "MAIN":
            thresholds[:, j] = 0.10
        elif b == "STAR":
            thresholds[:, j] = 0.20
        elif b == "BJ":
            thresholds[:, j] = 0.30
        else:  # CHINEXT: 10% until 2020-08-24, 20% after
            cut = calendar.searchsorted(pd.Timestamp("2020-08-24"), side="left")
            thresholds[:cut, j] = 0.10
            thresholds[cut:, j] = 0.20
    ch = change.to_numpy(dtype=np.float32, copy=False)
    eff = thresholds - buffer
    up = np.isfinite(ch) & (ch >= eff)
    dn = np.isfinite(ch) & (ch <= -eff)
    return up, dn


def run_backtest(
    signal: pd.DataFrame,
    *,
    close_adj: pd.DataFrame,
    open_adj: Optional[pd.DataFrame] = None,
    change: Optional[pd.DataFrame] = None,
    factor: pd.DataFrame,
    amount: pd.DataFrame,
    eligible: Optional[pd.DataFrame] = None,
    benchmark: Optional[pd.Series] = None,
    config: BacktestConfig = BacktestConfig(),
    weight_fn: Optional[WeightFn] = None,
    share_conversions: Sequence[ShareConversion] = (),
    risk_policy=None,
    recovery_gate: Optional[pd.Series] = None,
) -> BacktestResult:
    """Run a daily backtest over the intersection of ``signal`` and the panel.

    For opening execution, limits use adjusted open / previous observed close
    and ``change`` must be None. For closing execution, ``change`` can supply
    an explicitly verified close return. Eligibility, capacity, and weight
    inputs use the previous session; today's close only marks end-of-day NAV.

    **Do not feed the provider's ``change.day.bin`` here without checking it.**
    In the legacy Qlib sample it equals ``close.pct_change()``, but in
    ``cn_data_v2`` it is the *unadjusted* price return: verified against that
    dump, ``|change - raw_return| < 5e-08`` while ``|change - close.pct_change()|``
    reaches **0.82** on corporate-action days.  Using it breaks limit detection --
    a 10-for-10 split reads as a -50% move, giving 1,441 spurious limit-down days
    over a 2.36M-row sample, which silently blocks legitimate buys.
    """
    spec = config.spec
    if weight_fn is None:
        weight_fn = make_topk_dropout(spec)

    dates = signal.index
    codes = list(signal.columns)
    j_of = {c: j for j, c in enumerate(codes)}
    n_dates, n_codes = len(dates), len(codes)
    conversion_days = prepare_conversions(share_conversions, dates, codes, factor)
    conversion_records = []
    retired = np.zeros(n_codes, dtype=bool)

    close = close_adj.reindex(index=dates, columns=codes).to_numpy(dtype=np.float32, copy=False)
    if spec.deal_price == "close":
        deal = close
    elif spec.deal_price == "open":
        if open_adj is None:
            raise ValueError("deal_price='open' requires open_adj")
        deal = open_adj.reindex(index=dates, columns=codes).to_numpy(dtype=np.float32, copy=False)
    else:
        raise ValueError(f"unsupported deal_price: {spec.deal_price!r}")
    if spec.rebalance_mode not in ("set_change", "target_weights"):
        raise ValueError(f"unsupported rebalance_mode: {spec.rebalance_mode!r}")
    previous_close = close_adj.reindex(index=dates, columns=codes).ffill().shift(1)
    if spec.deal_price == "open" and change is not None:
        raise ValueError("opening execution requires change=None; daily close returns are future information")
    if change is None:
        change = pd.DataFrame(deal, index=dates, columns=codes) / previous_close - 1.0
    fac = factor.reindex(index=dates, columns=codes).to_numpy(dtype=np.float32, copy=False)
    amt = amount.reindex(index=dates, columns=codes).to_numpy(dtype=np.float32, copy=False)
    elig = (
        eligible.reindex(index=dates, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
        if eligible is not None
        else np.isfinite(close)
    )
    sig = signal.to_numpy(dtype=np.float32, copy=False)

    limit_up, limit_dn = _limit_matrices(change.reindex(index=dates, columns=codes), dates, codes, config.limit_buffer)

    # valuation price: last observed close (suspended names keep their last mark)
    val_px = pd.DataFrame(close, index=dates, columns=codes).ffill().to_numpy(dtype=np.float32, copy=False)
    last_seen = np.full(n_codes, -10**9, dtype=np.int64)

    shares = np.zeros(n_codes, dtype=np.float64)
    cash = float(config.initial_cash)

    lag = int(spec.signal_lag)
    if lag < 1:
        raise ValueError("signal_lag must be at least 1")
    buy_cost, sell_cost = config.cost.buy_cost, config.cost.sell_cost
    slip = config.cost.slippage_bps / 10000.0
    min_cost = config.cost.min_cost
    part_limit = spec.participation_limit

    nav_hist = np.full(n_dates, np.nan)
    gross_ret = np.zeros(n_dates)
    turnover_hist = np.zeros(n_dates)
    cost_hist = np.zeros(n_dates)
    writeoff_hist = np.zeros(n_dates)
    cash_hist = np.zeros(n_dates)
    recovery_hist = np.zeros(n_dates)
    weight_limit_trigger = np.zeros(n_dates, dtype=bool)
    weight_limit_unresolved = np.zeros(n_dates, dtype=bool)
    risk_no_quote = np.zeros(n_dates, dtype=np.int32)
    risk_limit_down = np.zeros(n_dates, dtype=np.int32)
    risk_capacity = np.zeros(n_dates, dtype=np.int32)
    execution_max_weight = np.zeros(n_dates)
    drawdown_state_hist = np.zeros(n_dates, dtype=np.int32)
    decision_drawdown_hist = np.zeros(n_dates)
    drawdown_unresolved = np.zeros(n_dates, dtype=bool)
    high_watermark = float(config.initial_cash)
    risk_state = 0
    flat_since = None
    resume_events = []
    trade_records = []
    w_hist = np.zeros((n_dates, n_codes), dtype=np.float32)
    nhold_hist = np.zeros(n_dates, dtype=np.int32)
    blocked_b = np.zeros(n_dates, dtype=np.int32)
    blocked_s = np.zeros(n_dates, dtype=np.int32)
    cash_shortfall = np.zeros(n_dates, dtype=np.int32)
    min_cash = [float("inf")]  # most negative cash balance seen (should stay >= 0)

    # NOTE on `signal_lag`: only the *signal* is delayed, never the book.  The
    # decision is taken on the execution day using the signal from `t = i - lag`
    # together with the holdings and tradability observed *now*.  An earlier
    # version queued (holdings, weights) pairs at decision time, so at lag=2 it
    # decided against stale holdings; `set_change` semantics then saw "the names I
    # meant to sell are still here" and re-traded, inflating turnover 5x
    # (21% -> 106%) and turning +15.6%/yr into -8.1%/yr.  That was an engine
    # artefact, NOT signal decay.  The auditor's control (`signal.shift(lag-1)`
    # with lag=1) reproduces the numbers this implementation now produces.

    for i in range(n_dates):
        px = previous_close.iloc[i].to_numpy(dtype=np.float32)
        pos_val = shares * np.nan_to_num(px, nan=0.0).astype(np.float64)
        nav_now = cash + pos_val.sum()
        if risk_policy is None:
            resumed_today = False
            if (risk_state == 2 and config.resume_after_flat_sessions is not None
                    and flat_since is not None and i - flat_since > config.resume_after_flat_sessions):
                risk_state = 1
                resumed_today = True
                high_watermark = nav_now
                resume_events.append(dict(flat_date=str(dates[flat_since].date()),
                                          resume_date=str(dates[i].date()), cycle_initial_nav=float(nav_now)))
                flat_since = None
            high_watermark = max(high_watermark, nav_now)
            known_drawdown = 1.0 - nav_now / high_watermark
            decision_drawdown_hist[i] = known_drawdown
            if config.drawdown_limits is not None:
                half_trigger, exit_trigger = config.drawdown_limits
                if known_drawdown >= exit_trigger:
                    risk_state = 2
                elif known_drawdown >= half_trigger:
                    risk_state = max(risk_state, 1)
        else:
            gate_index=i-lag
            gate=gate_index>=0 and bool(recovery_gate.iloc[gate_index])
            risk_state,resumed_today=risk_policy.step(i,nav_now,not (shares!=0).any(),gate)
            high_watermark=risk_policy.high_watermark
            known_drawdown=1-nav_now/high_watermark
            decision_drawdown_hist[i]=known_drawdown
            if resumed_today:
                event=risk_policy.events[-1]
                resume_events.append(dict(flat_date=str(dates[event['flat_index']].date()),resume_date=str(dates[i].date()),whole_account_peak=high_watermark,resume_nav=nav_now))
        drawdown_state_hist[i] = risk_state
        # Decisions above use yesterday's account mark. Delivery changes shares,
        # never cash or the high-water mark; converted shares are sellable today.
        for event, source_j, target_j, source_factor, target_factor in conversion_days.get(i, ()):
            removed = float(shares[source_j])
            raw_received = removed * source_factor * event.ratio
            added = raw_received / target_factor
            shares[source_j] = 0.0
            shares[target_j] += added
            retired[source_j] = True
            if removed != 0:
                conversion_records.append(dict(date=str(dates[i].date()), source=event.source, target=event.target,
                    source_adjusted_removed=removed, target_adjusted_added=added,
                    source_raw_entitlement=removed*source_factor, target_raw_entitlement=raw_received,
                    source_factor=source_factor, target_factor=target_factor, ratio=event.ratio,
                    announced_at=event.announced_at, record_date=event.record_date,
                    cash_change_cny=0.0, fee_cny=0.0))
        p = deal[i].astype(np.float64)
        tradable = np.isfinite(p) & (p > 0) & ~retired
        # Use the execution quote where available; suspension keeps its prior mark.
        execution_marks = np.where(tradable, p, px)
        execution_values = shares * np.nan_to_num(execution_marks, nan=0.0).astype(np.float64)
        nav_exec = cash + float(execution_values.sum())
        overweight = np.zeros(n_codes, dtype=bool)
        if config.enforce_weight_limit and nav_exec > 0:
            overweight = execution_values > float(spec.max_weight) * nav_exec
            weight_limit_trigger[i] = overweight.any()
            risk_no_quote[i] = int((overweight & ~tradable).sum())
            risk_limit_down[i] = int((overweight & tradable & limit_dn[i]).sum())

        # ---- 1. decide on the signal from t = i - lag, then execute today ----
        pending = None
        t_sig = i - lag
        if risk_state < 2 and t_sig >= 0 and i > 0 and (resumed_today or t_sig % max(1, config.rebalance_every) == 0):
            _scores = sig[t_sig]
            _e = elig[i - 1] & np.isfinite(_scores) & ~retired
            _held = set(np.flatnonzero(shares != 0).tolist())
            pending = weight_fn(i - 1, _scores, _e, _held, nav_now) or None
            if pending is not None and risk_state == 1:
                pending = {j: w * .5 for j, w in pending.items()}

        half_budget_exceeded = risk_state == 1 and execution_values.sum() > float(spec.risk_degree) * .5 * nav_exec
        if pending is None and (overweight.any() or half_budget_exceeded):
            # A risk-only order preserves the other holdings and never buys.
            pending = {int(j): float(execution_values[j] / nav_exec)
                       for j in np.flatnonzero(shares)}
        if risk_state == 2:
            pending = {}  # zero targets reissue blocked exits and forbid all buys

        if pending is not None:
            if nav_exec > 0:
                target_w = np.zeros(n_codes, dtype=np.float64)
                for j, w in pending.items():
                    target_w[j] = w
                if spec.max_weight is not None:
                    target_w = np.minimum(target_w, float(spec.max_weight))
                if risk_state == 1 and target_w.sum() > float(spec.risk_degree) * .5:
                    target_w *= float(spec.risk_degree) * .5 / target_w.sum()
                f_i = np.nan_to_num(fac[i], nan=np.nan)
                # `p_safe` is zero wherever we cannot trade.  Using the raw price
                # here would let `0 * NaN` poison every downstream `.sum()` and
                # silently cancel the whole day's basket -- which is exactly the
                # failure mode that a synthetic-only test suite cannot see.
                p_safe = np.where(tradable, p, 0.0)
                target_sh = np.zeros(n_codes, dtype=np.float64)
                if spec.rebalance_mode == "set_change" and risk_state == 0:
                    # Qlib-faithful: existing positions are never resized; only
                    # membership changes trade.  Buys split the cash freed by the
                    # sells equally, keeping a `risk_degree` cash buffer.
                    held_mask = shares != 0
                    tgt_mask = target_w > 0
                    sell_mask = held_mask & ~tgt_mask
                    keep_mask = held_mask & tgt_mask
                    buy_mask = (~held_mask) & tgt_mask & tradable
                    target_sh[keep_mask] = shares[keep_mask]
                    n_buy = int(buy_mask.sum())
                    if n_buy > 0:
                        proceeds = float((shares[sell_mask] * p_safe[sell_mask]).sum())
                        cash_avail = max(0.0, cash + proceeds)
                        per_name = cash_avail * float(spec.risk_degree) / n_buy
                        # Honour the concentration cap.  Without this the daily
                        # buy budget is spread over only the *new* names, so each
                        # can exceed max_weight (auditor measured p95 0.100 and
                        # max 0.140 against a 0.05 cap).  qlib applies the same
                        # kind of per-order cash cap.
                        if spec.max_weight is not None:
                            per_name = min(per_name, float(spec.max_weight) * nav_exec)
                        target_sh[buy_mask] = per_name / p[buy_mask]
                else:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        target_sh = np.where(
                            tradable, target_w * nav_exec / np.where(tradable, p, 1.0), 0.0
                        )
                if config.enforce_weight_limit:
                    cap_sh = float(spec.max_weight) * nav_exec / np.where(tradable, p, 1.0)
                    target_sh = np.minimum(target_sh, cap_sh)

                # round real share lots (buy down, sell down) using the factor
                real_now = shares * np.nan_to_num(f_i, nan=1.0).astype(np.float64)
                real_tgt = target_sh * np.nan_to_num(f_i, nan=1.0).astype(np.float64)
                lot = max(1, int(config.trade_unit))
                delta_real = real_tgt - real_now
                buying = delta_real > 0
                delta_lots = np.floor(np.abs(delta_real) / lot) * lot * np.sign(delta_real)
                # Sell enough whole lots to cross the cap; ordinary target sells
                # keep the existing floor rule. Full liquidation handles odd lots.
                risk_sell = overweight & (delta_real < 0)
                if risk_state > 0:
                    risk_sell |= delta_real < 0
                delta_lots[risk_sell] = -np.minimum(
                    np.ceil(-delta_real[risk_sell] / lot) * lot, real_now[risk_sell])
                delta_lots[buying] = np.maximum(delta_lots[buying], 0.0)
                # full liquidation is allowed in odd lots
                full_exit = (target_w <= 0) & (real_now > 0)
                delta_lots[full_exit] = -real_now[full_exit]
                with np.errstate(invalid="ignore", divide="ignore"):
                    delta_sh = np.where(np.isfinite(f_i) & (f_i > 0), delta_lots / f_i, 0.0)
                delta_sh = np.nan_to_num(delta_sh, nan=0.0, posinf=0.0, neginf=0.0)
                # A name that cannot trade today must not move in EITHER direction.
                # Gating only the buy side let a suspended holding be "sold" at the
                # zeroed `p_safe`, which made the position vanish with no proceeds.
                delta_sh = np.where(tradable, delta_sh, 0.0)

                # ---- frictions ------------------------------------------
                is_buy = delta_sh > 0
                is_sell = delta_sh < 0
                blk = np.zeros(n_codes, dtype=bool)
                blk |= is_buy & limit_up[i]
                blk |= is_sell & limit_dn[i]
                blocked_b[i] = int((is_buy & limit_up[i]).sum())
                blocked_s[i] = int((is_sell & limit_dn[i]).sum())
                delta_sh[blk] = 0.0

                if config.enforce_capacity and part_limit is not None and np.isfinite(part_limit):
                    notional = np.abs(delta_sh) * p_safe
                    cap = part_limit * np.nan_to_num(amt[i - 1], nan=0.0).astype(np.float64)
                    over = notional > cap
                    risk_capacity[i] = int((overweight & (delta_sh < 0) & over).sum())
                    with np.errstate(invalid="ignore", divide="ignore"):
                        scale = np.where(over & (notional > 0), cap / notional, 1.0)
                    delta_sh *= np.nan_to_num(scale, nan=0.0)

                # Capacity trims must still leave valid exchange lots. A complete
                # sale may include the odd shares remaining in a holding.
                full_sale = (delta_sh < 0) & np.isclose(-delta_sh, shares)
                real_delta = np.nan_to_num(delta_sh * f_i, nan=0.0)
                rounded = np.floor(np.abs(real_delta) / lot) * lot * np.sign(real_delta)
                delta_sh = np.divide(rounded, f_i, out=np.zeros_like(rounded), where=tradable & (f_i > 0))
                delta_sh[full_sale] = -shares[full_sale]
                traded_notional = float((np.abs(delta_sh) * p_safe).sum())
                if traded_notional > 0:
                    def _fees() -> float:
                        bn = delta_sh[delta_sh > 0] * p_safe[delta_sh > 0]
                        sn = -delta_sh[delta_sh < 0] * p_safe[delta_sh < 0]
                        return float(np.maximum(bn * buy_cost, min_cost).sum()
                                     + np.maximum(sn * sell_cost, min_cost).sum()
                                     + (bn.sum() + sn.sum()) * slip)

                    b_notional = float((delta_sh[delta_sh > 0] * p_safe[delta_sh > 0]).sum())
                    s_notional = float((-delta_sh[delta_sh < 0] * p_safe[delta_sh < 0]).sum())

                    # Reserve the requested orders' fees before sizing buys.
                    # Shrinking and rounding buys cannot increase their fees.
                    buy_idx = delta_sh > 0
                    if b_notional > 0:
                        reserved_fees = _fees()
                        avail = max(0.0, cash + s_notional - reserved_fees)
                        if risk_state == 1:
                            # Blocked sells remain invested. Replacement buys may
                            # use only the room left in the actual half exposure.
                            remaining_stock_value = float(execution_values.sum()) - s_notional
                            exposure_room = max(0.0, float(spec.risk_degree) * .5
                                                * (nav_exec - reserved_fees) - remaining_stock_value)
                            avail = min(avail, exposure_room)
                        scale = min(1.0, avail / b_notional)
                        buy_real = delta_sh[buy_idx] * f_i[buy_idx] * scale
                        delta_sh[buy_idx] = np.floor(buy_real / lot) * lot / f_i[buy_idx]
                        b_notional = float((delta_sh[buy_idx] * p_safe[buy_idx]).sum())
                    fees = _fees()

                    traded_notional = b_notional + s_notional
                    for j in np.flatnonzero(delta_sh):
                        notional = abs(delta_sh[j]) * p_safe[j]
                        rate = buy_cost if delta_sh[j] > 0 else sell_cost
                        order_fee = max(notional * rate, min_cost) + notional * slip
                        trade_records.append(dict(
                            date=dates[i], instrument=codes[j], adjusted_shares=float(delta_sh[j]),
                            raw_shares=float(delta_sh[j] * f_i[j]), raw_price=float(p_safe[j] / f_i[j]),
                            notional_cny=float(notional), fee_cny=float(order_fee),
                            cash_change_cny=float(-delta_sh[j] * p_safe[j] - order_fee)))
                    cash -= float((delta_sh * p_safe).sum()) + fees
                    cash_shortfall[i] = cash < -1e-6
                    min_cash[0] = min(min_cash[0], cash)
                    shares = shares + delta_sh
                    shares[np.abs(shares) < 1e-9] = 0.0
                    turnover_hist[i] = traded_notional / nav_exec
                    cost_hist[i] = fees / nav_exec

        if config.enforce_weight_limit or risk_state > 0:
            post_values = shares * np.nan_to_num(execution_marks, nan=0.0).astype(np.float64)
            post_nav = cash + float(post_values.sum())
            if config.enforce_weight_limit:
                weight_limit_unresolved[i] = (post_values > float(spec.max_weight) * post_nav + 1e-6).any()
            if post_nav > 0:
                execution_max_weight[i] = float((post_values / post_nav).max())
            if risk_state > 0:
                permitted = float(spec.risk_degree) * .5 * post_nav if risk_state == 1 else 0.
                drawdown_unresolved[i] = post_values.sum() > permitted + 1e-6

        # ---- 2. stale-position write-down before end-of-day valuation -------
        # Keyed off the RAW close (not the forward-filled valuation price), so a
        # stock that stops printing actually accumulates staleness.  Suspended
        # names keep their last mark and are never traded; only a genuinely
        # long-dead name is written down.
        traded_today = np.isfinite(close[i])
        last_seen[traded_today] = i
        confirm = config.delist_confirm_days
        if confirm is not None:
            gone = (shares != 0) & ((i - last_seen) > confirm)
            if gone.any():
                lp = np.nan_to_num(val_px[i][gone], nan=0.0).astype(np.float64)
                writeoff = shares[gone] * lp * float(config.delist_recovery_rate)
                proceeds = float(writeoff.sum())
                cash += proceeds
                recovery_hist[i] = proceeds
                # the loss is realised against NAV on this day
                lost = float((shares[gone] * lp).sum()) - proceeds
                writeoff_hist[i] = lost
                shares[gone] = 0.0

        if risk_state == 2 and flat_since is None and not (shares != 0).any():
            flat_since = i

        # ---- 3. mark to market after all account changes ---------------------
        px = val_px[i]
        pos_val = shares * np.nan_to_num(px, nan=0.0).astype(np.float64)
        nav_now = cash + pos_val.sum()
        nav_hist[i] = nav_now
        cash_hist[i] = cash
        if i > 0 and nav_hist[i - 1] > 0:
            gross_ret[i] = nav_now / nav_hist[i - 1] - 1.0
        if nav_now > 0:
            w_hist[i] = (pos_val / nav_now).astype(np.float32)
        nhold_hist[i] = int((shares != 0).sum())

    nav = pd.Series(nav_hist, index=dates, name="nav")
    returns = nav.pct_change()
    weights = pd.DataFrame(w_hist, index=dates, columns=codes)
    bench = benchmark.reindex(dates) if benchmark is not None else None

    return BacktestResult(
        nav=nav,
        returns=returns,
        gross_returns=pd.Series(gross_ret, index=dates),
        turnover=pd.Series(turnover_hist, index=dates),
        cost=pd.Series(cost_hist, index=dates),
        weights=weights,
        n_holdings=pd.Series(nhold_hist, index=dates),
        blocked_buys=pd.Series(blocked_b, index=dates),
        blocked_sells=pd.Series(blocked_s, index=dates),
        writeoff_loss=pd.Series(writeoff_hist, index=dates, name="writeoff_loss_cny"),
        cash=pd.Series(cash_hist, index=dates, name="cash_cny"),
        trades=pd.DataFrame(trade_records, columns=["date", "instrument", "adjusted_shares", "raw_shares", "raw_price",
                                                   "notional_cny", "fee_cny", "cash_change_cny"]),
        drawdown_state=pd.Series(drawdown_state_hist, index=dates, name="drawdown_state"),
        decision_drawdown=pd.Series(decision_drawdown_hist, index=dates, name="previous_close_drawdown"),
        benchmark=bench,
        meta=dict(
            execution_version="v9_bounded_reentry_research",
            share_conversions=conversion_records,
            corporate_action_valuation="last source quote until destination listing; fractional adjusted-share entitlements",
            resume_after_flat_sessions=config.resume_after_flat_sessions,
            resume_events=resume_events,
            resume_trade_on_release=True,
            risk_peak_scope="whole_account" if risk_policy is not None else ("cycle_since_resume" if config.resume_after_flat_sessions is not None else "whole_account"),
            bounded_reentry=risk_policy is not None,
            permanent_global_stop=risk_policy.permanent if risk_policy is not None else False,
            drawdown_limits=config.drawdown_limits,
            drawdown_reference="previous_observed_close_portfolio_nav",
            drawdown_final_state=risk_state,
            drawdown_unresolved_at_execution_days=int(drawdown_unresolved.sum()),
            enforce_weight_limit=config.enforce_weight_limit,
            weight_limit_trigger_days=int(weight_limit_trigger.sum()),
            weight_limit_unresolved_at_execution_days=int(weight_limit_unresolved.sum()),
            max_single_weight_after_execution=float(execution_max_weight.max()),
            weight_limit_blocked_position_days=dict(
                missing_execution_quote=int(risk_no_quote.sum()),
                limit_down=int(risk_limit_down.sum()),
                capacity_trimmed=int(risk_capacity.sum())),
            eligibility_reference="previous_session",
            capacity_reference="previous_session_turnover_proxy",
            limit_reference="execution_quote_over_previous_observed_close",
            initial_cash_cny=config.initial_cash,
            writeoff_recovery_cny=float(recovery_hist.sum()),
            deal_price=spec.deal_price,
            signal_lag=lag,
            rebalance_mode=spec.rebalance_mode,
            top_k=spec.top_k,
            n_drop=spec.n_drop,
            participation_limit=part_limit,
            # non-zero means buys had to be trimmed to avoid a negative cash
            # balance -- i.e. the capacity cap or a blocked sell bit.  Should be
            # rare; if it is large, the capacity assumption is too tight.
            cash_shortfall_days=int(cash_shortfall.sum()),
            min_cash=float(min_cash[0]),
            cost=vars(config.cost),
        ),
    )


def build_panel_frames(panel, codes: Sequence[str], start=None, end=None) -> Dict[str, pd.DataFrame]:
    """Load the minimal frame set the engine needs, consistently sliced."""
    codes = list(codes)
    return dict(
        close_adj=panel.load("close", codes=codes, start=start, end=end),
        open_adj=panel.load("open", codes=codes, start=start, end=end),
        change=panel.load("change", codes=codes, start=start, end=end),
        factor=panel.load("factor", codes=codes, start=start, end=end),
        volume=panel.load("volume", codes=codes, start=start, end=end),
    )
