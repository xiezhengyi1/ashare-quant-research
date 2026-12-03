"""Persist the champion's daily portfolio weights + a reproduction README.

Task-4 requires "冠军模型的预测信号与权重落盘，供审计员独立复现".  The signal was
saved but the weights were not -- this closes that gap by re-running the (cheap,
deterministic) backtest from the frozen signal file.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\save_champion_artifacts.py
"""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPTS)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import v2data as vd  # noqa: E402
from quantlab.core import metrics as M  # noqa: E402
from run_exec_cost_sensitivity import rebacktest  # noqa: E402

CHAMPS = [("HOLDOUT_csi300_h10_ndrop1", "csi300"),
          ("csi300_h10_ndrop1", "csi300"),
          ("csi800_rank_s42", "csi800")] + [
    (f"csi300_rank_h10_ndrop1_s{s}", "csi300") for s in (42, 7, 2024, 99, 123)
]

BASE_UNIVERSE = {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                 "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                 "cooldown_days": 60}


def make_base(pool: str, end: str = "2026-09-29"):
    """Base data for a specific pool.  The universe mask MUST match the pool the
    signal was produced on, otherwise `eligible` silently blocks most names and
    the reproduction no longer matches the recorded run."""
    cfg = vd.deep_update(vd.default_cfg(), {
        "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": end,
                 "base_market": pool, "exclude_bj": True, "universe": BASE_UNIVERSE},
        "features": {"vwap": "real"},
    })
    return vd.build_base(cfg, verbose=False)

README = """# 冠军模型复现说明（auditor 用）

## 冠军配置（样本内选定后冻结）
- 池：`csi300`（`instruments/csi300.txt` 的 PIT 分段；**注意该文件含 2021-06-30→08-02 的已知前视**，
  已做敏感性：剔除该窗口后结果略好，前视不是点估计来源）
- 特征：Alpha158（numpy 实现 `quantlab/alpha/npf.py`）+ **真实 `vwap`**（审计员已验证
  `vwap == amount*10/volume` 到 float32 精度），`winsor_mad=5`，`cs_norm=zscore`
- 模型：LightGBM，qlib 官方 Alpha158 超参原样；`num_boost_round=1000`，早停在**验证折**上
- 标签：`kind="next", horizon=10`（= `close(t+11)/close(t+1) - 1`，与 `signal_lag=1, deal_price="open"` 对齐）
- 组合：`top_k=50, n_drop=1, max_weight=0.05, risk_degree=0.95, rebalance_mode="set_change"`
- 执行：`signal_lag=1`，`deal_price="open"`；成本：买 0.05% / 卖 0.15% / 最低 5 元 / 滑点 5bp
- 折：`quantlab.core.cv.make_folds`（expanding，`valid=250/test=250/step=250/embargo=5/label_horizon=21` ⇒ purge=26）

## 复现命令
```powershell
$py = "qlib\\.venv\\Scripts\\python.exe"
# 1) 样本内 walk-forward（2015-01 → 2023-12）
& $py -W ignore experiments\\alpha_lab\\_scripts\\run_csi300_grid.py
# 2) 一次性 hold-out（2024-01 → 2026-09）—— 已使用过一次，勿再用于选型
& $py -W ignore experiments\\alpha_lab\\_scripts\\run_holdout_oos.py
# 3) 敏感性（执行四宫格 / 成本 / 2021 前视）
& $py -W ignore experiments\\alpha_lab\\_scripts\\run_exec_cost_sensitivity.py
```

## ⚠️ 环境陷阱（会让整个结论作废）
1. **不要用 `python -c` 在工作目录根下运行**：工作目录里有个名为 `qlib` 的目录，
   会被当成命名空间包而掩盖已安装的 qlib（`qlib.__file__ is None`）。用脚本文件运行，
   或先 `import qlib` 再往 `sys.path` 加工作目录。
2. **`cn_data_v2` 的 `volume` 单位是「手」**，`volume_scale()=100`；真实成交额 = `close*volume*100`。
   用旧口径会让容量约束把买单砍掉 99%。
3. **不要向 `run_backtest` 传 `change=`**：`cn_data_v2` 的 `change.day.bin` 是**未复权**收益，
   会把送转日误判为跌停（data-builder 实测 1441 个假跌停日）。传 `None` 让引擎用
   `close_adj.pct_change()` 才是对的。
4. **`instruments/all.txt` 混了 6 个指数序列**，横截面排序/中性化之前必须用 `is_stock_code` 过滤。

## 数据窥探审计
- hold-out 窗口：`2024-01-01 → 2026-09-29`，**仅在 `HOLDOUT_csi300_h10_ndrop1` 中使用过一次**；
  之后所有选择只用样本内 purged walk-forward + 多种子 + 预登记的 csi800 泛化检验。
- 每次运行的 `metrics.json` 的 `audit` 字段记录 `holdout_touched`（只有 hold-out 那次为 `true`）。
- `n_trials` = `trials.jsonl` 行数（含全部负面结果），冠军的 DSR 用累计值计算。

## 结论（不得软化）
**未检测到统计显著、可复现的选股 alpha。** 见 `LEADERBOARD.md` 顶部。
"""


def main():
    bases: dict[str, object] = {}
    for name, pool in CHAMPS:
        d = CR.OUT_ROOT / name
        if not (d / "pred.parquet").exists():
            print(f"[skip] {name}: no pred.parquet")
            continue
        if pool not in bases:
            bases[pool] = make_base(pool)
        base = bases[pool]
        sig = pd.read_parquet(d / "pred.parquet")
        res, perf, e, ep, bench, pool_ret = rebacktest(sig, base, n_drop=1, top_k=50)
        w = res.weights
        w = w.loc[:, (w != 0).any(axis=0)]
        w.to_parquet(d / "weights.parquet")
        pd.DataFrame({"turnover": res.turnover, "cost": res.cost, "n_holdings": res.n_holdings,
                      "returns": res.returns, "bench": bench.reindex(res.returns.index),
                      "pool_ew": pool_ret.reindex(res.returns.index)}).to_parquet(d / "report.parquet")
        pos = w.stack()
        pos = pos[pos != 0]
        pos.rename("weight").to_frame().to_csv(d / "positions_daily.csv")
        pool_pp = M.periods_per_year(pool_ret.dropna().index)
        print(f"[{name}] pool={pool} weights {w.shape}; ann={perf.ann_return*100:.2f}% "
              f"excPOOL={ep['excess_ann_return']*100:.2f}% IR={ep['information_ratio']:.3f} "
              f"pool_ew_ann={M.ann_return(pool_ret.dropna(), pool_pp)*100:.2f}%; positions rows={len(pos)}")
    (CR.OUT_ROOT / "REPRODUCE.md").write_text(README, encoding="utf-8")
    print("wrote REPRODUCE.md")


if __name__ == "__main__":
    main()
