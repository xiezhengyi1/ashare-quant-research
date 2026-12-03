# CSI300 Alpha158 + LightGBM 基线

## 实验状态

- 状态：成功
- MLflow Run ID：`37e3f6fe7cf24ba0b9de813b0b4727d8`
- 数据：Qlib 官方 A 股日线样例
- 股票池：CSI300
- 训练集：2008-01-01 至 2014-12-31
- 验证集：2015-01-01 至 2016-12-31
- 测试及回测：2017-01-01 至 2020-08-01
- 因子：Alpha158
- 模型：LightGBM
- 最佳迭代：20
- 最佳训练集 L2：0.981173
- 最佳验证集 L2：0.993746

## 信号指标

| 指标 | 数值 |
| --- | ---: |
| IC | 0.046384 |
| ICIR | 0.377919 |
| Rank IC | 0.048605 |
| Rank ICIR | 0.403807 |
| 预测样本数 | 261,300 |

## 回测配置

- 策略：TopkDropoutStrategy
- 持仓数：50
- 每日换出数：5
- 初始资金：100,000,000
- 买入费率：0.05%
- 卖出费率：0.15%
- 最低费用：5
- 基准：SH000300

## 回测结果

| 指标 | 策略（含成本） | 沪深300基准 | 超额收益（含成本） |
| --- | ---: | ---: | ---: |
| 年化收益 | 21.9721% | 11.3561% | 10.6159% |
| 信息比率 | 0.9996 | 0.5987 | 1.1867 |
| 最大回撤 | -27.5582% | -37.0479% | -10.0053% |

- 不含成本的年化超额收益：15.2438%
- 不含成本的超额信息比率：1.7036
- 日均换手率：19.4875%
- 日均交易成本：0.0194%

## 产物

- 训练模型：`mlruns/1/37e3f6fe7cf24ba0b9de813b0b4727d8/artifacts/params.pkl`
- 预测信号：`mlruns/1/37e3f6fe7cf24ba0b9de813b0b4727d8/artifacts/pred.pkl`
- 标签：`mlruns/1/37e3f6fe7cf24ba0b9de813b0b4727d8/artifacts/label.pkl`
- 每日回测报告：`mlruns/1/37e3f6fe7cf24ba0b9de813b0b4727d8/artifacts/portfolio_analysis/report_normal_1day.pkl`
- 持仓记录：`mlruns/1/37e3f6fe7cf24ba0b9de813b0b4727d8/artifacts/portfolio_analysis/positions_normal_1day.pkl`
- 实验数据库：`mlflow.db`

## 复现命令

在当前目录运行：

```powershell
$env:MLFLOW_DISABLE_AGENT_HINT='1'
..\..\qlib\.venv\Scripts\qrun.exe workflow.yaml
```

## 数据限制

该结果用于验证研究管线，不代表可直接实盘。官方样例数据截至 2020-09-25，回测期间存在少量缺失收盘价；数据包未提供 `factor.day.bin` 时，Qlib 使用复权价格模式执行回测。
