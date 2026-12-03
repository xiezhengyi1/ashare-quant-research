# 将2024–2025年新上市ETF纳入轮动

从上交所历史上市披露目录取出277只未在原157只池中的候选，归档2024–2025年未复权报价。272只在训练截止前有交易，共52,176条日线。100只在训练期至少一天同时满足63个历史成交观察、最近20日有18个有效观察且成交额中位数不低于5,000万元，纳入257只的扩展池。2026年的新增ETF清单固定为这100只。模型每天重新判断交易资格，形成完整63期收益前不产生信号。 [科创人工智能ETF实际上市公告示例](https://etf.sse.com.cn/disclosure/ssenotice/c/c_20250312_10775649.shtml)

新增100只ETF的23,458条成交日线、92项现金分红及7项拆分已归档。分红日期与金额采用行情商现金流明细，逐项关联同一基金的交易所公告。拆分按原公告核对权益登记日与比例，根据下一交易日价格跳变核对生效日。21项上市前份额折算均发生在首条交易记录之前，对二级市场仓位不作变换。4只ETF的2025年最后一个交易日开收盘价与iFinD一致。 [拆分结果公告示例](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-08/589520_20250908_O71T.pdf)

行情面板保留上市前空白。仿真时只有从未挂牌且无持仓的头寸以零值计入账户，买卖使用实际开盘价。复核检查上市前持仓为零。原池157只以相同策略、起点和成本做训练期配对对照。旧池抽样重放的账本和成交与原引擎一致。

比较慢动量、近期加速和趋势延续。趋势延续用63日方向效率和距42日最高点距离补充价格动量。同一组合的两批错峰资金彼此去重，剔除63日相关系数达到0.82的组合，10日或20日调仓，每批1只或2只。目标总仓位不超过95%，年化组合预估波动预算为22%或50%。选股和预计波动只用当时可见行情。

20万元模拟本金，无杠杆，每笔5元、单边滑点0.05%，按最早下一交易日开盘模拟成交。训练按三个区段、四个既定调仓起点和三种成本或成交延迟组合评估。24条策略分别在原池和扩展池各跑864次。扩展池候选的最差训练收益不低于−5%、最大回撤不超过15%且净收益中位数至少5%，方可冻结第一名。排序优先看净收益下四分位和最差回撤。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_data train_quotes
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_actions train
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_actions train --verify
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_v12 train
```

以下步骤要求已有规则锁。此前研究查看过2026年行情，流程隔离可复核，真正独立的验证仍需后来未见的行情。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_actions validation
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_actions validation --verify
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_new_listings_v12 validate
```

## 训练结果

24个扩展池候选全部未通过。下四分位最高的趋势延续方案取得2.39%的下四分位和8.36%的中位训练净收益。同参数的原池配对相比，扩展池收益差中位数为+3.34个百分点。扩展池最差收益−6.88%，最差回撤21.33%。新增ETF的最高实际曝险依训练区段和起点而异，部分情景超过90%。本轮生成了1,728个训练账本摘要，没有冻结模型或运行2026年验证。

`stability_new_listings_diagnostic` 按前一日股票类ETF参与度分成低于或等于40%、40%至60%、高于60%三档。参与度为过去63日收益为正的ETF比例，并按相关邻居数量倒数加权。两个候选在高于60%的三个区段平均单日收益均为正。该归因的四个起点共享行情，不能把这些日观测当成相互独立的样本。
