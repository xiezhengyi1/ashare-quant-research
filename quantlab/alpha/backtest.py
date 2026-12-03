"""Cost-aware backtest wrapper.

Phase-1 prototyping deliberately reuses **qlib's own** backtest engine
(``qlib.backtest.backtest`` + the ``SimulatorExecutor``) with exactly the cost
model of the frozen baseline (``open_cost=0.0005``, ``close_cost=0.0015``,
``min_cost=5``, ``limit_threshold=0.095``, ``deal_price=close``).  Nothing is
re-implemented, so baseline and candidate numbers come from one engine.

From phase 2 onwards the authoritative numbers must instead come from
``quantlab/core`` once the Lead freezes it; this module then only exists for
prototype comparability.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import metrics


@dataclass
class CostConfig:
    open_cost: float = 0.0005
    close_cost: float = 0.0015
    min_cost: float = 5.0
    limit_threshold: float = 0.095
    deal_price: str = "close"

    def scale(self, k: float) -> "CostConfig":
        return CostConfig(
            open_cost=self.open_cost * k,
            close_cost=self.close_cost * k,
            min_cost=self.min_cost * k,
            limit_threshold=self.limit_threshold,
            deal_price=self.deal_price,
        )

    def exchange_kwargs(self) -> dict:
        return {
            "limit_threshold": self.limit_threshold,
            "deal_price": self.deal_price,
            "open_cost": self.open_cost,
            "close_cost": self.close_cost,
            "min_cost": self.min_cost,
        }

    def as_dict(self) -> dict:
        return asdict(self)


EXECUTOR_CONFIG = {
    "class": "SimulatorExecutor",
    "module_path": "qlib.backtest.executor",
    "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
}


def _resolve_end_time(pred: pd.Series, end_time) -> pd.Timestamp:
    if end_time is not None:
        return pd.Timestamp(end_time)
    from qlib.data import D

    cal = pd.DatetimeIndex(D.calendar(start_time=None, end_time=None, freq="day"))
    last = pred.index.get_level_values(0).max()
    pos = int(cal.searchsorted(last, side="right"))
    return pd.Timestamp(cal[min(pos, len(cal) - 1)])


def run_backtest(
    pred: pd.Series,
    strategy_cfg: dict,
    benchmark: str = "SH000300",
    start_time=None,
    end_time=None,
    account: float = 100_000_000.0,
    costs: CostConfig | None = None,
    fill_pred: bool = True,
):
    """Run qlib's backtest and return ``(report_normal, metrics_dict)``."""
    from qlib.backtest import backtest as qlib_backtest
    from qlib.utils import fill_placeholder

    costs = costs or CostConfig()
    if fill_pred:
        strategy_cfg = fill_placeholder(strategy_cfg, {"<PRED>": pred})
    start_time = pd.Timestamp(start_time if start_time is not None else pred.index.get_level_values(0).min())
    end_time = _resolve_end_time(pred, end_time)

    portfolio_metric_dict, _indicator_dict = qlib_backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy_cfg,
        executor=EXECUTOR_CONFIG,
        benchmark=benchmark,
        account=account,
        exchange_kwargs=costs.exchange_kwargs(),
        pos_type="Position",
    )
    report, positions = portfolio_metric_dict["1day"]
    m = metrics.portfolio_metrics_from_report(report)
    m["backtest_start"] = str(start_time.date())
    m["backtest_end"] = str(end_time.date())
    m["costs"] = costs.as_dict()
    return report, m, positions
