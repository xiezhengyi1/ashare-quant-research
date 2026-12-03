# 月末买单延迟的训练样本上界

一个思路 agent 提出固定策略。两名 GPT-6.1 Terra 子 agent 分别重建名义权重变化及复核交易历法。我从上一轮已保存的分日目标独立反推出完整目标，三项计数一致。沿用 257 只 ETF、20 万元模拟本金、20 日轮换、每批两只、22% 波动预算和原有四起点。

预设月末为自然月的最后一个交易日。只对当天上涨且成交额超过此前 20 日中位数的国内权益 ETF，尝试在月末信号之后把原分两次的新增买单集中到第二次。目标最宽可行性统计纳入所有 ETF、所有正权重变动，并忽略涨跌和成交额。对同一日期和 ETF 跨起点去重。按压力成交情景，延迟后的完整买单需要能在本训练区段内的第三个后续交易日开盘成交。 [2024 年上交所休市安排](https://big5.sse.com.cn/site/cht/www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20231226_5733941.shtml) [2025 年上交所休市安排](https://www.sse.com.cn/disclosure/announcement/general/c/c_20241223_10767108.shtml)

| 训练区段 | 所有月末增权 | 第三个后续交易日仍在区段内 | 加上当日上涨条件 |
| --- | ---: | ---: | ---: |
| 2024 年下半年 | 2 | 2 | 1 |
| 2025 年上半年 | 5 | 5 | 3 |
| 2025 年下半年 | 11 | 10 | 8 |
| 合计 | 18 | 17 | 12 |

17 笔在 8 个不同的决策日发生，低于预设总量至少 30 笔、每段至少 8 笔的要求。另有累计至少 10 只不同 ETF 的要求。12 笔的统计仍包含非国内权益 ETF，且尚未检验成交额，正式触发数最多为 12 笔。规则在样本量检查阶段被否决，本轮未回放净值或打开 2026 年 ETF 验证分区。 [逐条权重证据](month_end_nominal_buys.csv) [逐区段样本数](upper_bound_by_fold.csv) [独立历法核对](../month_end_audit_v36/calendar_evidence.md) [输入与输出摘要](manifest.json)

同时预检了公司业绩修正能否与基金成分对接。已从南方中证 500 ETF 的历史定期报告抽取 500 条已披露持仓，并保留报告期末与实际发布时间。点时成分覆盖和三份公司公告样本已核对，公告的数字格式及基金快照的覆盖范围仍限制正式因子测试。 [持仓样本与点时口径](../earnings_weight_probe_v36/README.md) [成分覆盖](../earnings_membership_v36/coverage_notes.md) [三份公告的原始版本与时点](../earnings_release_probe_v36/report.md)

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_month_end_feasibility_v36
```
