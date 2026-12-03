# 第十三批回测技能来源与适用性

2026 年 12 月 2 日通过公开 GitHub REST API 查询默认分支 `main`。星标是查询时的快照，固定链接对应下表的提交。本批以只读方式审阅上游，沿用本地账户模拟。

| 仓库 | 星标 | 许可证 | `main` 提交与 UTC 时间 |
| --- | ---: | --- | --- |
| [tradermonty/claude-trading-skills](https://api.github.com/repos/tradermonty/claude-trading-skills) | 9,460 | [MIT](https://github.com/tradermonty/claude-trading-skills/blob/9d83e780186940c9e2fff093c8eb5aa9a76ad2c2/LICENSE) | [`9d83e780186940c9e2fff093c8eb5aa9a76ad2c2`](https://github.com/tradermonty/claude-trading-skills/commit/9d83e780186940c9e2fff093c8eb5aa9a76ad2c2)，2026-12-02 13:22:27 |
| [ml4t/skills](https://api.github.com/repos/ml4t/skills) | 54 | [Apache-2.0](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/LICENSE) | [`691857537a0c8befc11dc2f2ad7a458b7c7e801c`](https://github.com/ml4t/skills/commit/691857537a0c8befc11dc2f2ad7a458b7c7e801c)，2026-10-27 12:25:14 |

## TraderMonty Backtest Expert

- `skills/backtest-expert/SKILL.md` 和 `skills/backtest-expert/scripts/evaluate_backtest.py` 分别提供压力测试流程和汇总评分。评价器输入往返数、胜率、平均盈亏、回撤、回测年限、参数数与滑点标志。其质量总分和决策门槛并行输出，滑点缺测和样本过少可以限制结论。该评分只看输入摘要，无法从逐笔数据识别成交偏差、交易相关性或前视。30 笔和五年属于上游通用经验阈值，项目验收仍按冻结协议和实际账本确定。[技能](https://github.com/tradermonty/claude-trading-skills/blob/9d83e780186940c9e2fff093c8eb5aa9a76ad2c2/skills/backtest-expert/SKILL.md) · [评分代码](https://github.com/tradermonty/claude-trading-skills/blob/9d83e780186940c9e2fff093c8eb5aa9a76ad2c2/skills/backtest-expert/scripts/evaluate_backtest.py)
- 本轮沿用预先固定的基础与加压账户，单边滑点由 5 bp 加至 10 bp 时重新撮合并计算可买股数。披露往返数、期末权益、最大回撤和费用。参数稳健性的可迁移做法是检查相邻设定是否出现断崖，且参数邻域须在训练期事前规定。本轮预注册范围是两条退出规则，额外扫参属于后续训练研究。[本轮协议](PROTOCOL.md)

## ML4T 验证与成本

- `validation/walk-forward-cv/SKILL.md` 和 `validation/purging-embargo/SKILL.md` 要求按时间推移验证并清除跨验证起点的训练标签。示例的索引间隔按行计数，A 股横截面需要按交易日整组切分，并按每条标签真实终点清洗，终点等于下一折首日也应剔除。包含测试段之后训练样本的通用清洗示例用于组合交叉验证。本轮用于模拟顺序部署的时间检验只使用过去数据。当前规则研究用 2024–2025 年弱年净收益选退出，再历史重放已看过的 2026 区间，这支持历史对照，独立验证证据来自后续冻结观察。[滚动验证](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/validation/walk-forward-cv/SKILL.md) · [清洗和隔离](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/validation/purging-embargo/SKILL.md)
- `backtest/cost-model/SKILL.md` 区分佣金、价差、滑点、冲击和参与率。以权重变化推算成本的单资产示例适合解释尺度关系，实盘规则需逐笔重算。A 股模拟还要明确整手股数、买入当日不可卖出、卖出税费、触及限价时的成交依据及停复牌、涨跌停约束。本轮对滑点的压力测试验证成本敏感性，开盘或限价的可成交性需要独立的成交证据。[成本模型](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/backtest/cost-model/SKILL.md)
- `backtest/sensitivity-analysis/SKILL.md` 用参数邻域上多个指标共同检验稳健性。`concepts/backtest-overfitting/SKILL.md` 要求记录包括非正式试验在内的所有尝试，避免重复查阅同一验证期后把峰值当作可复现结果。多重试验调整需要完整试验记录和足够的数据，当前两条退出规则的历史对照可以报告敏感程度，无法建立独立的 2026 验收证据。[参数敏感性](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/backtest/sensitivity-analysis/SKILL.md) · [回测过拟合](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/concepts/backtest-overfitting/SKILL.md)
- `data/define-universe/SKILL.md` 要求按历史生效日期重建成分范围，保留退市事件与当时已知的流动性。本轮训练只覆盖有历史数据的中际旭创，适用范围受限于这个标的和两年市场条件。其余标的和海外合约没有同口径训练证据。[点时股票池](https://github.com/ml4t/skills/blob/691857537a0c8befc11dc2f2ad7a458b7c7e801c/data/define-universe/SKILL.md) · [本轮协议](PROTOCOL.md)
