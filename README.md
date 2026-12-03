# A 股与 ETF 量化研究

本仓库归档 A 股与 ETF 的策略代码、实验记录和模拟结果。最近一轮把已在 2024—2025 年锁定的低开策略移到十只其他股票上。20 万元本金在 2026 年 1 月 5 日至 12 月 2 日的期末模拟权益为 **203,321.21 元**，净收益 **+1.66%**，最大回撤 **4.05%**。十只股票中四只盈利。扣除最大赢家后，其余九只合计亏 1,000.93 元。目标净收益为 50%。

| 阅读入口 | 内容 |
|---|---|
| [第 18 轮完整报告](experiments/stock_50pct_20261201/round18/REPORT.md) | 十股对照、交易成本、收益集中度与未平仓损益 |
| [第 18 轮 2026 年分股账目](experiments/stock_50pct_20261201/round18/test/audit_stocks.csv) | 每只股票的已实现和未平仓损益 |
| [第 17 轮训练与历史复核](experiments/stock_50pct_20261201/round17/REPORT.md) | 两倍波幅线的选取及原有股票的对照 |
| [研究目标与轮次索引](experiments/stock_50pct_20261201/GOAL.md) | 历轮策略假设、结果和局限 |
| [ETF 研究](experiments/ifind_etf_200k_20261130) | ETF 轮动、择时、回撤与稳定性研究 |
| [量化研究框架](quantlab) | 数据处理、因子、回测、模拟盘和测试 |

## 复核已发表的结果

使用 Python 3.11 或更新版本，在仓库根目录执行以下命令。第二条命令核对锁定策略的文件指纹，并从分股损益与逐日权益重新计算三组规则在三个年度的终值和最大回撤。离线复核使用仓库内的模拟结果。

```sh
python -m pip install -r requirements-round18.txt
python run_round18.py verify
```

## 用自行取得的行情重放第 18 轮

从仓库根目录用 BaoStock 采集不复权日线、两根盘中五分钟线与权益分派。每只股票各分配 2 万元，训练按年从现金开始，验证独立以 20 万元起步。以下路径和命令均相对于仓库根目录。

```sh
python -m experiments.stock_50pct_20261201.round18.fetch experiments/stock_50pct_20261201/round18/data/train 2023-11-01 2025-12-31 2024-01-01 000001 000333 000651 000858 000895 002415 002475 002594 000338 000157
python run_round18.py train
python -m experiments.stock_50pct_20261201.round18.fetch experiments/stock_50pct_20261201/round18/data/test 2025-11-01 2026-12-02 2026-01-05 000001 000333 000651 000858 000895 002415 002475 002594 000338 000157
python run_round18.py test
python -m experiments.stock_50pct_20261201.round18.audit test --start 2026-01-01 --end 2026-12-02
```

重放入口从采集目录读取交易日历，执行原始锁定的买卖与记账程序。再次重放会在本地生成完整逐股逐日交易账本。行情商历史修订可能影响重放结果。原始行情、iFinD 授权数据、Qlib 本地数据库和模型二进制保存在研究环境中；早期报告中的原始数据路径指向该实验环境。近期结果按当日收盘估值，包含尚未卖出的持仓。
