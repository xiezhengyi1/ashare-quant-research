# 汇率与利率的训练期诊断

用同花顺iFinD按季度取得2024–2025年日频数据。人民币兑美元中间价486条，中债10年期即期收益率499条，美国10年期国债收益率499条。美债日数据逐日与[FRED DGS10](https://fred.stlouisfed.org/series/DGS10)核对，499条全部一致。查询端可能省略长序列，采集拒绝被截断的响应，原始季度响应保存在 `raw/`。

信号只使用更早日期的中间价与中债收益率。美债额外等到下一美国观测日之后的中国日期，避免利用沪深收盘后才公布的数据。该约定保守模拟发布时点，未取得逐日首次发布版本。[外汇交易中心中间价说明](https://www.chinamoney.com.cn/english/bmkcpr/index.html?tab=2) · [中债发布时点](https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/more?locale=cn_zh) · [美联储H.15](https://www.federalreserve.gov/Releases/h15/)

在同一套价格规则、同起点和同成本下，分别测试汇率上行减仓、利率上行减仓、两项同时触发才减仓，以及用历史ETF收益与宏观变化的敏感度给排序加分。只测试训练期。

| 宏观敏感度排序相对价格对照 | 配对净收益差中位数 | 该段最差最大回撤 |
| --- | ---: | ---: |
| 2024年第4季度 | +0.60个百分点 | -8.90% |
| 2025年上半年 | -2.80个百分点 | -15.28% |
| 2025年下半年 | +5.35个百分点 | -11.64% |

敏感度排序在两个区段增加净收益，2025年上半年落后且超过15%回撤门槛。三个简单减仓版本均未在所有区段提供净收益改善。本轮保留数据和诊断结果，未用这些宏观规则重新跑2026年。

复跑使用 `.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_macro_data` 和 `.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_macro_diagnostic`。
