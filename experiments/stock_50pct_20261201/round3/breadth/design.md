# 市场状态与价格风险候选

固定规则，无监督模型、拟合参数或前瞻收益标签。2023 年仅用于指标准备，信号从 2024 年开始；候选只在 A（2024-07 至 2024-12）、B（2025-01 至 2025-06）、C（2025-07 至 2025-12）评价。不存在跨期标签。每个候选使用收盘日 t 当时的行情、上市记录和中证 800 历史成分，由统一账本最早在下一交易日开盘处理。分数越高越优先。市场状态关闭时单独输出 0，开启输出 1，股票分数不随仓位状态改变。

## 通用定义

C、H、L 为复权收盘、最高、最低，A 为数据源成交额。正常交易为 C > 0 且成交量 > 0。评分股票需为 t 日成分、正常交易、截至 t 至少有 120 个正常交易日、最近 20 日成交额中位数至少 50,000（数据源单位）。个股收益 r = C / C[-1] - 1，要求相邻日期均正常交易。市场收益 m 是在上一交易日已经入选的成分中、当天能够计算 r 的股票等权平均。市场指数 M = cumprod(1+m)。B(n) 是 t 日当前成分且正常交易、拥有完整 n 日复权收盘窗口的股票中，收盘高于 n 日简单移动平均线者的比例。所有窗口长度以交易日数计，要求完整观测，标准差用 ddof=0。R(x) 表示仅在该候选当日具备全部指标且满足评分资格的股票内，对 x 做升序百分位排名（并列平均）。SMA 指简单移动平均。

## 预设四候选

1. defensive_low_risk。0.50 R(-60 日每日 r 标准差) + 0.30 R(-60 日下行半偏差) + 0.20 R(C/C[-60]-1)。下行半偏差为最近 60 日 min(r,0) 平方均值的平方根；强调平缓路径和对下跌的防御，同时保留少量中期动量。仅当 M >= SMA120(M) 或 B(60) >= 0.45 时持仓，否则现金。
2. persistent_trend。0.50 R(C[-5]/C[-60]-1) + 0.30 R((C/C[-60]-1) / 60 日日收益标准差) + 0.20 R(最近 60 日 r > 0 的日数占比)。回避以最近一周涨幅主导的路径，强调中期趋势持续性。仅当 B(60) >= 0.52 且 M >= SMA60(M) 时持仓。
3. market_residual_reversal。用截至前一日的 60 日样本估计个股市场 beta = cov(r,m)/var(m)，两项均使用同一配对观测窗口，随后计算当日残差 e = r - beta*m。分数为 R(-最近 5 日残差和)，以市场冲击无法解释的短期回撤为买入依据。仅当 B(20) >= 0.36 且 M/M[-5]-1 >= -0.045 时持仓。
4. compression_breakout。0.45 R(C / 最近 40 日最高 H - 1) + 0.30 R(-过去 10 日均值(H/L-1) / 在这 10 日之前的 40 日均值(H/L-1)) + 0.25 R(sign(r) * log(A / 之前 20 日 A 中位数))。最高 H 窗口包含 t，区间压缩截至 t-1，成交额冲击用 t 日偏离历史参考水平来确认。仅当 B(20) >= 0.52 且 B(20) >= B(20)[-5] 时持仓。

## 接口

工作区根目录运行 python -m experiments.stock_50pct_20261201.round3.breadth.score --data-dir PATH --out-dir PATH。训练输出 train_scores.pkl 为 datetime,instrument 两层索引以及四个分数列和 fold；exposure.csv 三列为 date,model,exposure。冻结后通过 --model NAME --start YYYY-MM-DD --end YYYY-MM-DD 仅加载并计算指定模型所需字段，输出 test_scores.pkl（指定分数列及 fold=TEST）及对应 exposure.csv。预热数据只用于计算历史滚动指标。资金 20 万、无杠杆、每折五个起点和成本均由统一账本执行。

单模型推断命令（在工作区根目录执行；示例使用训练数据演练）：

```powershell
.venv-paper/Scripts/python.exe -m experiments.stock_50pct_20261201.round3.breadth.score --data-dir experiments/stock_50pct_20261201/data_audit/train_csi800_2023_2025 --out-dir experiments/stock_50pct_20261201/round3/breadth/cli_check --model market_residual_reversal --start 2024-07-06 --end 2024-07-13
```

正式推断请替换数据目录、模型、输出目录和日期参数。评分和仓位都只使用数据源 calendars/day.txt 中位于闭区间 [start, end] 的交易日，周末及交易所休市日无记录。使用包含至少 120 个交易日历史观测的同源数据目录预热。测试评分文件为 test_scores.pkl，fold 固定为 TEST，仓位文件为 exposure.csv。为保留训练仓位文件，正式推断使用独立输出目录。
