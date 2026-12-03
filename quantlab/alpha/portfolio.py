"""Portfolio construction strategies on top of qlib's exchange/executor.

Two families are exposed:

``topk_dropout`` (default)
    qlib's own :class:`~qlib.contrib.strategy.signal_strategy.TopkDropoutStrategy`.
    This is the *frozen baseline* strategy and is used verbatim, so baseline and
    candidate numbers share an identical cost/execution engine.

``weight_target``
    :class:`WeightTargetStrategy` -- a turnover-buffered, weight-aware extension:
    a keep-zone buffer (buy top-K, only sell once a name leaves top-(K+buffer)),
    equal / soft-max / inverse-vol weighting, and a per-name weight cap
    (the "risk-constrained" portfolio variant).  Order generation follows
    qlib's TopkDropout order construction exactly (same ``deal_order`` cash
    accounting, same lot rounding, same limit/suspension handling).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy


# --------------------------------------------------------------------------- #
# config -> strategy dict
# --------------------------------------------------------------------------- #
def strategy_config(cfg: dict) -> dict:
    """Turn a portfolio config dict into a qlib strategy config."""
    kind = cfg.get("kind", "topk_dropout")
    if kind == "topk_dropout":
        return {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {
                "signal": "<PRED>",
                "topk": int(cfg.get("topk", 50)),
                "n_drop": int(cfg.get("n_drop", 5)),
                "hold_thresh": int(cfg.get("hold_thresh", 1)),
                "method_sell": cfg.get("method_sell", "bottom"),
                "method_buy": cfg.get("method_buy", "top"),
                "forbid_all_trade_at_limit": bool(cfg.get("forbid_all_trade_at_limit", True)),
                "risk_degree": float(cfg.get("risk_degree", 0.95)),
            },
        }
    if kind == "weight_target":
        return {
            "class": "WeightTargetStrategy",
            "module_path": "quantlab.alpha.portfolio",
            "kwargs": {k: v for k, v in cfg.items() if k != "kind"} | {"signal": "<PRED>"},
        }
    raise ValueError(f"unknown portfolio kind {kind!r}")


# --------------------------------------------------------------------------- #
# custom strategy
# --------------------------------------------------------------------------- #
class WeightTargetStrategy(BaseSignalStrategy):
    """Turnover-buffered, weight-aware Topk portfolio."""

    def __init__(
        self,
        *,
        signal=None,
        topk: int = 50,
        n_drop: int | None = 5,
        buffer: int = 0,
        weight: str = "equal",
        softmax_temp: float = 1.0,
        max_weight: float | None = None,
        hold_thresh: int = 1,
        only_tradable: bool = False,
        forbid_all_trade_at_limit: bool = True,
        **kwargs,
    ):
        super().__init__(signal=signal, **kwargs)
        if n_drop is None:
            n_drop = max(1, topk // 10)
        self.topk = int(topk)
        self.n_drop = int(n_drop)
        self.buffer = int(buffer)
        self.weight = weight
        self.softmax_temp = float(softmax_temp)
        self.max_weight = max_weight
        self.hold_thresh = int(hold_thresh)
        self.only_tradable = bool(only_tradable)
        self.forbid_all_trade_at_limit = bool(forbid_all_trade_at_limit)

    # -- helpers ----------------------------------------------------------
    def _tradable(self, code, trade_start_time, trade_end_time, direction) -> bool:
        try:
            return bool(
                self.trade_exchange.is_stock_tradable(
                    stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=direction
                )
            )
        except Exception:
            return False

    def _weights(self, codes: list[str], score: pd.Series) -> np.ndarray:
        s = score.reindex(codes).to_numpy(dtype=float)
        if self.weight == "equal" or len(codes) == 0:
            w = np.ones(len(codes))
        elif self.weight == "softmax":
            z = s - np.nanmax(s)
            z = np.where(np.isfinite(z), z, 0.0)
            w = np.exp(z / max(self.softmax_temp, 1e-6))
        elif self.weight == "inv_vol":
            # rank-based inverse score: lower score gets more weight
            r = np.argsort(np.argsort(s))
            w = 1.0 / (1.0 + r)
        else:
            raise ValueError(f"unknown weight scheme {self.weight!r}")
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            w = np.ones(len(codes))
        return w / w.sum()

    # -- main -------------------------------------------------------------
    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None:
            return TradeDecisionWO([], self)
        pred_score = pred_score.dropna().sort_values(ascending=False)
        if pred_score.empty:
            return TradeDecisionWO([], self)
        rank = {c: i for i, c in enumerate(pred_score.index)}

        current_temp = copy.deepcopy(self.trade_position)
        cash = current_temp.get_cash()
        held = list(current_temp.get_stock_list())

        keep_bound = self.topk + self.buffer
        keep_zone = lambda c: rank.get(c, 10**9) < keep_bound  # noqa: E731

        # 1) turnover-limited sell list
        sell_candidates = [c for c in held if not keep_zone(c)]
        sell_candidates.sort(key=lambda c: rank.get(c, 10**9), reverse=True)
        if self.n_drop is not None and len(sell_candidates) > self.n_drop:
            sell_candidates = sell_candidates[: self.n_drop]

        time_per_step = self.trade_calendar.get_freq()
        sell_list = []
        for code in sell_candidates:
            if self.hold_thresh > 1 and current_temp.get_stock_count(code, bar=time_per_step) < self.hold_thresh:
                continue
            if not self._tradable(code, trade_start_time, trade_end_time, OrderDir.SELL):
                continue
            sell_list.append(code)

        sell_orders = []
        for code in sell_list:
            amt = current_temp.get_stock_amount(code=code)
            order = Order(
                stock_id=code,
                amount=amt,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(order):
                sell_orders.append(order)
                trade_val, trade_cost, _ = self.trade_exchange.deal_order(order, position=current_temp)
                cash += trade_val - trade_cost

        # 2) buy list
        remain = [c for c in held if c not in set(sell_list)]
        n_buy = max(0, self.topk - len(remain))
        add_pool = [c for c in pred_score.index if c not in set(held)]
        buy_pool = add_pool[: max(n_buy * 3, n_buy)]
        buy = []
        for code in buy_pool:
            if len(buy) >= n_buy:
                break
            if not self._tradable(code, trade_start_time, trade_end_time, None if self.forbid_all_trade_at_limit else OrderDir.BUY):
                continue
            buy.append(code)

        # 3) allocate
        total_value = float(current_temp.calculate_value())
        cap = self.max_weight * total_value if self.max_weight else None
        invest = cash * float(self.risk_degree)
        w = self._weights(buy, pred_score) if buy else np.zeros(0)

        buy_orders = []
        for code, wi in zip(buy, w):
            price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.BUY
            )
            if price is None or not np.isfinite(price) or price <= 0:
                continue
            value = invest * float(wi)
            if cap is not None:
                value = min(value, max(cap, 0.0))
            value = min(value, max(cash, 0.0))
            if value <= 0:
                continue
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start_time, end_time=trade_end_time)
            amount = self.trade_exchange.round_amount_by_trade_unit(value / price, factor)
            if amount is None or amount <= 0:
                continue
            order = Order(
                stock_id=code,
                amount=amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.BUY,
            )
            if not self.trade_exchange.check_order(order):
                continue
            trade_val, trade_cost, _ = self.trade_exchange.deal_order(order, position=current_temp)
            cash -= trade_val + trade_cost
            if cash <= 0:
                buy_orders.append(order)
                break
            buy_orders.append(order)

        return TradeDecisionWO(sell_orders + buy_orders, self)
