# ETF 持仓和业绩公告的训练资料覆盖

一个思路 agent 固定了公告版本、缺失值和信号的时间口径。两名 GPT-6.1 Terra 子 agent 分别核对公开公告和宽基基金持仓。协调端取得八只行业基金的报告，并独立校验公告来源和实际持仓覆盖。

## 已取得的持仓

10 只 ETF 共 40 份官方年报和中报。用于统计的表含 5,498 条持仓、1,311 个不同股票代码。对宽基及分列指数投资的行业报告使用指数投资部分，对未分列的报告使用披露的股票组合。三段训练期共 3,580 个 ETF-交易日，每日使用当时最近一份已公开的完整报告。八只行业 ETF 的快照年龄为 63 至 274 个日历日，权重反映各报告截面的真实持仓。所有披露日期早于 2026 年。 [行业与主题基金核对](../sector_holdings_v37/README.md) [宽基披露核对](../earnings_holdings_v37/README.md) [持仓股票全集与最早披露信号日](stock_universe_train.csv)

## 公告可用性

巨潮资讯试采固定 100 只历史中证 500 成分，97 只有可确认机构 ID，共取得 127 份去重公告元数据。按可用信号日划分，三段分别有 16、63、47 份。即使把报告期未知的公告全部计入，去重后的公司与报告期组合上界为 121，低于预设总量 150，第一段的 16 条也低于至少 40 条的要求。这个上界只覆盖试采范围。 [公告计数](../earnings_events_v37/metadata_by_fold.csv) [查询输入与输出](../earnings_events_v37/metadata_manifest.json)

三个区段各人工核验了三份公告。9 份能找到归母净利润金额，7 份能找到直接披露的同比值。样本保留同公司同报告期的初告及更正，重述前与重述后的两套数字分列。9 份抽样的字段可用率不能代替全范围核验。 [公告原文字段抽查](../earnings_events_v37/manual_field_review.csv)

另向 Baostock 查询 103 只股票的业绩预告和快报，206 个请求均成功，保留按披露日期过滤后的 237 条记录。接口也返回了 49 条实际披露晚于截止日的记录，均在归档前排除。在两边都成功查询的 97 只股票、相同披露日期范围内，按股票、披露日及公告类型配对，127 条巨潮键有 126 条可在 Baostock 找到。另有 1 条巨潮独有、2 条 Baostock 独有。对应键一致只能证明目录层面的复核，金额、同比口径和修正版本仍须逐份对照。 [规范化查询摘要](../earnings_normalized_v37/manifest.json) [两数据源差异](announcement_key_comparison.csv)

试采的 103 只股票占任一已披露组合的股票权重最高为 20.98%。3,580 个 ETF-交易日均未达到至少 90% 的权重覆盖门槛。未取得或未经验证的公司公告不能填为零，当前资料尚不足以生成可比较的事件收益样本。本轮没有拟合或冻结交易策略，也没有读取 2026 年 ETF 验证分区。 [逐基金区段覆盖](pilot_scope_by_fold.csv) [数据摘要](manifest.json)

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_normalized_earnings_v37
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_earnings_scope_audit_v37
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_earnings_source_crosscheck_v37
```
