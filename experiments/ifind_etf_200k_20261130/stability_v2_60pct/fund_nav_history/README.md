# 2024–2025年ETF单位净值档案

为257只ETF取得100,043条按估值日记录的单位净值。99,513条有成交的价格记录全部匹配到同日单位净值。5只预选样本在2025年最后一个交易日的单位净值与同花顺iFinD一致。档案按估值日期保存，没有逐日原始发布时间。公开基金文档说明部分境内ETF在次日披露估值，跨境产品的延迟仍需按基金单独核对。 [基金上市披露示例](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-01-02/561200_20240102_ETLS.pdf)

训练诊断将场内价相对同一估值日单位净值的差异，与基金自身63日中位数比较。估值信号分别延迟2和4个交易日，配对同日中性、高度相关的ETF，下一交易日开盘后衡量8日和20日收益。2日滞后、8日持有时，三段训练区间相对中性同类的收益差中位数分别为−0.13、+0.24、+0.16个百分点。折价收窄的幅度与可成交收益并未在各区间一致。未扣交易成本。两种滞后为诊断假设，真正使用前仍需基金公告发布时间证据。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_nav_history_data
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_nav_history_diagnostic
```
