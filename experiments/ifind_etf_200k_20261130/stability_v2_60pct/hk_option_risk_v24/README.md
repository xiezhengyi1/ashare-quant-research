# 港股期权隐含波动率风控

使用同花顺 iFinD 的恒指、国企指数及各自的 30 日隐含波动率指数。按半月请求并留存响应，用港交所日历去掉周末、节假日和 2024 年 9 月 6 日台风停市。供应商对一些非交易日沿用前值，这些报价单独报告。只用香港日期严格早于本地信号日的收盘数据，避免将港股当日收盘提前用于沪深 15:00 的信号。 [恒生波幅指数资料](https://www.hsi.com.hk/static/uploads/contents/en/dl_centre/factsheets/volatilityindexe.pdf) [恒生国指波幅指数](https://www.hsi.com.hk/zh-hk/indexes/all-indexes/index-details/?seriesCode=vhscei) [港交所 2024 年日历](https://www.hkex.com.hk/eng/prod/dataprod/Documents/2024%20HKEX%20Calendar.pdf) [港交所 2025 年日历](https://www.hkex.com.hk/-/media/HKEX-Market/News/HKEX-Calendar/2025-HKEX-Calendar.pdf) [台风停市公告](https://www.hkex.com.hk/News/Market-Communications/2024/2409062news?sc_lang=en)

比较 20 日已实现年化波动率、隐含波动率，以及隐含方差减已实现方差。最后一项以过去波动作为预期的近似。取两条指数各自最近 100 个香港交易日的百分位，再取平均。达到 78% 时降低风险，降至 60% 时恢复。范围比较全部非债券与现货黄金品种、以及与任一港股现金指数 63 日相关性至少 0.55 的基金。港股关联度至少需要 42 个可配对观察，并截至上一沪深交易日。减仓时相关目标权重乘以 0.55 或 0.75，释放资金留现金。

基础策略沿用 257 只 ETF，比较趋势持续性和近期加速，16 日两批错峰、每批两只，年化波动预算 25%。计划最多投入 95%，现金账本初始资金 20 万元，无杠杆，基础佣金每笔 5 元、单边滑点 0.05%，最早次日开盘成交。三个训练区段、四个起点和三套交易成本或成交延后情景，24 条风控规则及 2 条原仓位对照，共 936 次回放。

稳定门槛为最差净收益至少 −5%、最大回撤不超过 15%、净收益中位数至少 5%。按净收益减回撤幅度与原仓位对照，要求全情景改善的中位数为正，且至少两个训练区段改善。隐含和方差差值还须优于同仓位乘数和同范围的已实现波动率对照。第一名才冻结，排序按净收益下四分位。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_hk_option_data train
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_hk_option_v24 train
```

2026 年期权历史只在锁定后获取。项目早期已查看 2026 年国内 ETF 行情，完整独立验证需要未见的新数据。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_hk_option_data validation
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_hk_option_v24 validate
```

## 训练结果

取得 492 个香港交易日，每年 246 日。剔除供应商提供的 173 个非交易日，能找到上一个交易日的 172 条均与上次收盘值完全相同。2024 年末及 2025 年 10 月末的恒指波幅指数收盘值 22.35、21.10 与指数公司资料一致。2025 年恒指波幅和国指波幅的最高、最低收盘值与公开年度报告四舍五入后一致。 [指数资料和历史收盘](https://www.hsi.com.hk/static/uploads/contents/en/dl_centre/factsheets/volatilityindexe.pdf) [两只波幅指数的年度报告](https://www.hsi.com.hk/content/dam/wpb/hsil/en_hk/reports/content/20251231e.pdf)

936 个训练回放中无合格规则。下四分位最高的是根据已实现波动率为港股相关品种减仓。净收益中位数 6.87%，下四分位 3.42%，最大回撤 14.68%，最差净收益 −5.70%，未达到 −5% 门槛。使用隐含或方差差值的方案也未达到完整门槛。

另用 34 个不重叠窗口比较接下来 10 个香港交易日的实际波动率。隐含波动率与实际波动率的秩相关在三个训练区段分别为 0.618、0.164、0.524，已实现波动率对照为 0.673、0.045、0.420。隐含指标在两段排序较好，样本总量有限，且从波动预测到扣费收益还取决于资产选择和执行。方差差值的相关性在两段为负。

训练回放拒绝打开验证分区。本轮没有锁定规则或取用 2026 年历史。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_hk_option_diagnostic
```
