# 第五轮｜既有实验登记审计

## 核查结论

在工作区可见记录中，未找到 stock_50pct 项目之外可独立主张的合格登记。核查标准是 20 万元、无杠杆、用 2024–2025 年训练、主账户覆盖 2026-01-05 至 2026-11-30、每笔 5 元佣金和单边 5 bp 滑点，以及首次查看相关 2026 策略结果前已唯一固定主策略和起点。

本次核查使用注册文件、锁、源码中的实际调用依赖和协议的范围声明。项目目录日期和本地锁时间戳均只作线索，工作区根目录没有可查的 Git 版本历史，无法独立证明研究人员何时首次看到验证结果。没有打开验证绩效文件，也没有运行测试或回测。

## iFinD 20 万元 ETF 系列

- **return_goal** 明确属于探索。[`goal_screen.py` 第 90–121 行](../../../ifind_etf_200k_20261130/goal_screen.py#L90) 在 2025 年起的同段账本上遍历多个打分、持有数和频次，把 2026 区间表现直接纳入 `target_score`。[`goal_replay.py` 第 102–132 行](../../../ifind_etf_200k_20261130/goal_replay.py#L102) 依赖这个筛选文件，取该分数前十并补入 2025 单年第一，再对指定策略比较多个起点。代码中的两项重点账本是审计对象。整个入口缺少先于这一步筛选的唯一主策略和起点锁。
- **stability_v2_60pct 根实验** 最接近所需口径。[`lock.json`](../../../ifind_etf_200k_20261130/stability_v2_60pct/lock.json) 登记训练截止 2025-12-31，唯一规则为 `downside_efficiency`、4 槽、80% 目标总仓位、20 日调仓、无市场宽度降仓，主相位为 0。验证日历窗口写作 2026-01-01 至 2026-11-30，设计以首个实际交易日收盘发信号，次日开盘成交。[`backtest.py`](../../../ifind_etf_200k_20261130/backtest.py#L17) 固定 20 万元、每笔 5 元和单边 5 bp，[`stability.py`](../../../ifind_etf_200k_20261130/stability.py#L128) 把总仓位限制为 1。已核对现存 `stability_v2.py` 的 SHA-256 与主锁一致。
- **根实验的顺序证据和缺口。** [训练入口](../../../ifind_etf_200k_20261130/stability_v2.py#L110) 只用训练分区排名，并以排他创建方式写入单一配置和主相位。[`stability_v2_validation_data.py`](../../../ifind_etf_200k_20261130/stability_v2_validation_data.py#L37) 和[验证入口](../../../ifind_etf_200k_20261130/stability_v2.py#L152) 先读锁并核对哈希，再组装或读取验证输入。该依赖可以证明设计内的训练与验证先后关系。协议说明同一 2026 行情此前已用于其他研究，新增 ETF 的验证行情在本轮锁后收集，原 25 只复用旧验证文件。现有记录没有提供先于早期研究的锁，也没有锁定其 2026 输出的首次查看时点。[`README.md` 第 16、20 行](../../../ifind_etf_200k_20261130/stability_v2_60pct/README.md#L16)
- **stability_v2_60pct 后续轮次。** 核对到根锁外有九个 `lock.json`，分别为 `rank_v3`、`range_breakout_v5`、`reference_basis_v6`、`broad_rotation_v7`、`expanded_risk_regime_v13`、`shock_reversal_v14`、`daily_risk_switch_v18`、`macro_news_v22`、`signal_sleeves_v23`。锁结构含单条活动规则及一个主相位或一组预定相位等字段，支持各轮程序锁定，未见其中有与此前 2026 研究隔绝的时间证明。[`broad_rotation_v7` 协议第 22 行](../../../ifind_etf_200k_20261130/stability_v2_60pct/broad_rotation_v7/README.md#L22) 和 [`daily_risk_switch_v18` 协议第 13 行](../../../ifind_etf_200k_20261130/stability_v2_60pct/daily_risk_switch_v18/README.md#L13) 明示同段已先被研究。另抽查外层 `stability_2024_2025` 和 `multifactor` 的隔离说明，两者均披露之前接触过验证行情。[`stability_2024_2025` 第 9 行](../../../ifind_etf_200k_20261130/stability_2024_2025/README.md#L9) [`multifactor` 第 16 行](../../../ifind_etf_200k_20261130/multifactor/README.md#L16)

## 十月实验登记

| 家族 | 核查依据 |
| --- | --- |
| `multiasset_etf`、`etf_reversal`、`etf_staggered` | 注册窗口均从 2026-01-05 到 2026-10-09。多资产注册 10 万元并要求训练选择先封存。其单独的相位脚本再读取已封存选择和前一阶段结果用于对账。反转注册保留五个相位，比较在已检查过的 2026 数据上做。错峰注册将多组错峰和对照列为比较对象。 [多资产注册](../../../multiasset_etf_20261010/strategy_registration.json) [相位脚本](../../../multiasset_etf_20261010/run_phases.py#L21) [反转注册](../../../etf_reversal_20261010/registration.json) [错峰注册](../../../etf_staggered_20261010/registration.json) |
| `historical_quality`、`value_cashflow`、`cashflow_2024`、`trend_overlay`、`bounded_reentry` | 质量和现金流价值使用 2026 年 5 月末至 9 月末的诊断窗。前两者有训练先选再做 2026 诊断的约定，现金流价值注册也写有相位 0。2024 现金流是此前候选的历史延伸，趋势叠加和有界重新入场以已观察区间做机制检验。 [质量协议](../../../historical_quality_20261010/evaluation_protocol.json) [现金流价值注册](../../../value_cashflow_20261010/registration.json) [2024 延伸注册](../../../cashflow_2024_20261010/registration.json) [趋势注册](../../../trend_overlay_20261010/registration.json) [重新入场注册](../../../bounded_reentry_20261010/registration.json) |
| `fundamental_data`、`news_pilot` | 具备 2026-10-10 的前瞻注册记录，账户均为 10 万元。基本面前瞻协议规定注册后首个完整交易日才成为信号锚点，不能覆盖 1 月起点。 [基本面前瞻](../../../fundamental_data_20261010/forward_protocol.json) [新闻门控前瞻](../../../news_pilot_20261010/forward_gate_protocol.json) [新闻原始数据前瞻](../../../news_pilot_20261010/forward_raw_protocol.json) |
| `adaptive_learning`、`nonlinear_profit`、`recent_paper`、`return_search` | 注册账户为 10 万元，运行窗口不符合本轮跨度。收益搜索还以 2026 上半年做选择。 [自适应注册](../../../adaptive_learning_20261010/registration.json) [非线性注册](../../../nonlinear_profit_20261010/registration.json) [近期论文注册](../../../recent_paper_20261010/registration.json) [收益搜索注册](../../../return_search_20261010/registration.json) |
| `correlation_portfolio`、`rebalance_robustness`、`merger_corrected`、`loss_attribution` | 相关性组合声明使用已看过的 2025–2026 数据。相位稳健和换股合并修正复用冻结预测检验多个相位，账本终点为 2026-09-23。`loss_attribution` 只检查了顶层登记文件清单，未见可用于本轮的新注册。 [相关性注册](../../../correlation_portfolio_20261010/registration.json) [相位稳健注册](../../../rebalance_robustness_20261010/registration.json) [换股合并修正注册](../../../merger_corrected_20261010/registration.json) |

也核对了 `research_restart` 的 10 万元研究约束，以及 `autonomous_strategy_20261009`、`paper_volume_20261009`、`paper_turnover_20261009` 的登记线索。其余目录只在文件名盘点范围内，未逐一验证。工作区以外是否有独立登记，以及早期接触同段行情时是否运行过后来锁定的完全相同规则，仍未知。

