# 收盘信号

从仓库根目录执行。每次提供一个已收市的交易日，程序沿行情清单中的上一交易日逐日追溯至 2026-11-30。

```powershell
.venv-paper/Scripts/python.exe -B -m experiments.stock_50pct_20261201.forward_20261201.signals.build --date 2026-12-01
.venv-paper/Scripts/python.exe -B -m experiments.stock_50pct_20261201.forward_20261201.signals.verify
```

历史基线是 `data_audit/test_csi800_2025_20261130_dolt`。12 月同行图使用 2026-06-05 至 2026-11-30 的 120 个交易日，相关系数至少有 90 个配对观察。每个自然月第一个交易日换图，图的成分资格以此前最近一个交易日为准。两策略共同使用能计算同行与自身冲击的股票，按原回放的分数计算。分数按降序排列，同分按代码排列。

## 输入

逐日读取 `market/manifest_YYYY-MM-DD.json`、`market/bars_YYYY-MM-DD.csv` 与 `market/membership_YYYY-MM-DD.csv`。可用 `--market-dir` 指定来源目录。清单包含日期、上一交易日、两份 CSV 的 SHA-256 和行数、`coverage.csi800_complete`。成员文件以 `code,date` 列出当日全部 CSI 800 成分。行情文件须提供逐行来源和交易状态。正常成交股票使用与基线同尺度的 `adjusted_close`、`factor`、股数 `volume_shares` 及人民币金额 `amount_cny`，按历史 provider 存储单位转换。明确停牌或退市的行保留相应状态。

当日点时成分资格需要逐股确认。换月时还需要图候选股在相关性窗口的复权收盘观察，包括形成每一日收益率所需的前一日。历史 provider 之外的新成分可用 `--history-provider` 指定同日历、截至 2026-11-30 的扩充 Qlib provider。扩充 provider 应包含原样保留的基线股票数据及点时成员记录，在 `instruments/csi800_pit.txt` 中可用开始日期晚于基线截止日的成员记录登记新增代码，并为其提供可核对的 `close,volume,factor,amount` 预热数据。若已核实的官方上市日足以证明上市不足 120 个交易日，可在对应日的市场清单中填写 `verified_listing_dates`，将代码映射至含 `date` 与 `source` 的对象。这些股票当日确定不合格。

## 输出

- `status.json` 包含状态、可用来源与产物 SHA-256，以及同行图的观察窗口。状态为 `ready` 时可以创建空账户的首批候选。 `pending_data` 时需补齐状态文件所列证据。 `no_candidates` 表示已观测到完整所需输入，但当日两模型共同评分池为空。
- `rankings.csv` 的列为 `signal_date,model,symbol,score,rank`。`eligible.csv` 是原回放中应用共同有效性后的股票池。`candidates.csv` 为每个模型前十名，供首次空仓建仓。`peer_graph.csv` 保存当月各个同行关系和相关系数。
- `historical_verification.json` 记录 2026-11-30 和 2026-10-08 的截面复算。验证器使用原回放函数核对基线资格、共同评分池、图边及两个模型分值。
