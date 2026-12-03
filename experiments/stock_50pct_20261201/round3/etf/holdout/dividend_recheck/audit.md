# 冻结 ETF 主账户分派复核

范围为 2026-01-05 至 2026-11-30，使用 round3 的冻结账户 ETF balanced phase0。四笔查到的现金分派合计 1,638.92 元，与账本差额 0.00 元。未发现需要补记的基金份额折算。按已核实事件，期末净值为 193,672.90055 元，净收益率为 -3.163549725%，距 50% 的期末净值目标 300,000 元还差 106,327.09945 元。

## 四笔现金分派

| 基金 | 登记日 | 除息日 | 发放日 | 每份元 | 登记日收盘份额 | 应发及实账元 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 510300.SH | 2026-01-16 | 2026-01-19 | 2026-01-27 | 0.1230 | 6,800 | 836.40 |
| 511010.SH | 2026-03-24 | 2026-03-25 | 2026-03-30 | 0.5715 | 400 | 228.60 |
| 511010.SH | 2026-06-24 | 2026-06-25 | 2026-06-30 | 0.8144 | 400 | 325.76 |
| 511010.SH | 2026-09-17 | 2026-09-18 | 2026-09-23 | 0.6204 | 400 | 248.16 |

- 510300 的基金公司公告第 2 页提供原始字段，上交所披露的年度报告第 40 页另行确认了登记日及 1.23 元／10 份。上交所公告镜像第 3 页列出的 1 月 26 日是向指定证券公司划付日，投资者可领取日期为 1 月 27 日。[基金公司公告第 2 页](https://pdf.dfcfw.com/pdf/H2_AN202601111816921512_1.pdf#page=2) · [上交所披露第 3 页](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-01-12/510300_20260112_VTCZ.pdf#page=3) · [基金年度报告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/510300_20260331_W6CZ.pdf#page=40)
- 511010 三笔的精确金额分别为 5.715、8.144、6.204 元／10 份。iFinD 给出的登记、除息及发放日一致，每份金额仅显示两位小数，计算使用公告精度。9 月公告在证监会 EID 索引可见，官方 PDF 直链读取超时，已查阅新浪所载完整公告，页面标注公告来源为上交所。[3 月上交所公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-20/511010_20260320_Y87H.pdf#page=1) · [6 月上交所公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-22/511010_20260622_0EYP.pdf#page=1) · [9 月基金公司公告全文](https://vip.stock.finance.sina.com.cn/fund/go.php/vAkFundInfo_JJGKXX/q/5553062.phtml) · [证监会 EID 文件链接](https://eid.csrc.gov.cn/fund/disclose/instance_show_pdf_id.do?instanceid=1578624)

## 逐标的排查

| 基金 | 分派覆盖及结论 | 份额折算覆盖及结论 |
| --- | --- | --- |
| 510300.SH | [证监会披露索引镜像](https://www.lixinger.com/equity/fund/detail/sh/510300/510300/announcement?type=dividend)和[同花顺分红历史](https://basic.10jqka.com.cn/510300/bonus.html)均仅列冻结区间内上表 1 笔。iFinD 的按期查询漏返已知事件，其空结果不能证实分红为零。 | [折算索引](https://www.lixinger.com/equity/fund/detail/sh/510300/510300/announcement?type=split)最近公告为 2012-05-15。 |
| 511010.SH | [证监会披露索引镜像](https://www.lixinger.com/equity/fund/detail/sh/511010/511010/announcement?type=dividend)和 iFinD 均列上表 3 笔。索引中前一笔登记为 2025-12-25，[同花顺历史](https://basic.10jqka.com.cn/511010/bonus.html)列发放于 2025-12-31，在期初之前。 | [折算索引](https://www.lixinger.com/equity/fund/detail/sh/511010/511010/announcement?type=split)最近公告为 2013-03-07。分红公告中的标准券折算值用于质押式回购，账户基金份额事件仍为空。 |
| 513500.SH | [分红索引](https://www.lixinger.com/equity/fund/detail/sh/513500/513500/announcement?type=dividend)未列分红，[截至 11 月 30 日的分红送配页](https://fundf10.eastmoney.com/fhsp_513500.html)亦显示 2026 年无分红。 | [基金公司结果公告](https://static.cninfo.com.cn/finalpage/2022-03-30/1212733058.PDF#page=1)确认 2022-03-29 拆分，[折算索引](https://www.lixinger.com/equity/fund/detail/sh/513500/513500/announcement?type=split)未见 2026 年事件。 |
| 513520.SH | [天天基金档案](https://fund.eastmoney.com/513520.html)在 11 月下旬的快照中显示自成立以来 0 次分红，[11 月 30 日单位净值与累计净值均为 1.9666](https://stock.finance.sina.com.cn/fundInfo/view/FundInfo_LSJZ.php?symbol=513520)。iFinD 未返记录。 | [11 月下旬基金档案](https://fund.eastmoney.com/513520.html)列成立以来 0 次拆分，iFinD 未返折算记录。[上交所 11 月 30 日公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-11-30/513520_20261130_VGXI.pdf#page=1)的事项是溢价风险提示。 |
| 518880.SH | [分红索引](https://www.lixinger.com/equity/fund/detail/sh/518880/518880/announcement?type=dividend)已更新行情至 11 月 30 日，未列分红公告，iFinD 未返记录。 | [折算索引](https://www.lixinger.com/equity/fund/detail/sh/518880/518880/announcement?type=split)最新公告为 2013-07-26。[2026-03-05 上交所公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-05/513920_20260305_LXQM.pdf#page=1)为扩位证券简称变更。 |

未取得上交所或证监会针对全部五只标的返回的完整结构化事件查询结果。无事件结论依赖公开公告分类索引、到期可见数据和 iFinD 交叉检查。513520 的证监会分类折算镜像未能读取，使用 11 月下旬基金档案和 iFinD 折算表补充核查。

## 复跑

运行 `python verify.py`。以本目录人工摘录的公告字段 `events.csv` 为独立输入，程序从主账户收盘持仓精确重算逐笔应收，核对 12 条事件日志和全期每日应收余额、当日股息现金及扣除交易后实际现金变化。iFinD 查询参数及原返回保存在 `ifind_event_responses.json`。
