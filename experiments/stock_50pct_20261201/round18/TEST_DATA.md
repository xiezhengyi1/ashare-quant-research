# 扩池验证行情复核

验证规则锁定后，从 BaoStock 获取深市主板十股不复权行情。日线从 2025 年 11 月起预热。验证分钟线使用 2026-01-05 至 2026-12-02 的 5 分钟原始行情。`confirm` 是右端标记 10:00 的收盘价，`fill` 与 `volume` 来自右端标记 10:10 的首价与成交量，对应 10:05 开始的下一段。成交量是整段累计值，只能在 10:10 后完全得知，区间首价是回测成交估计。

实收 2,640 个日线证券日（2025-11-03 至 2026-12-02）和 2,210 个验证分钟证券日。十股日期逐一与交易日历相同，均无停牌和 ST。每条验证记录的确认价、成交参考价落在日内区间，成交量大于零且不超过日成交量。预热期有两次现金分红，验证期有 18 次，全部在除息日发放。该期间无送转，所有前收与上一交易日原始收盘的差异均对应公司行为。iFinD 25 个抽样证券日的 50 个上下限价全部一致，区间首价距任一限价不超过 0.10 元的两日均在其中。

`data/test/source` 保留交易日历、不复权日线和公司行为源表。`prev_close` 取 BaoStock `preclose`，现金按发放日、股份按可交易上市日入账。美的集团 2026-06-29 和 2026-11-30 的除息参考价减去按 A 股总股本摊薄的分红，账户按实际持股可得的每股 3.80 元和 0.50 元记账。五粮液 2026-07-16 实际每股派 2.5796852 元，BaoStock 记录至六位小数。立讯精密的每股分红也保留 BaoStock 六位小数口径。[美的年报分配实施公告](https://www.hkexnews.hk/listedco/listconews/sehk/2026/0622/2026062201359_c.pdf) · [美的中期分配实施公告](https://www1.hkexnews.hk/listedco/listconews/sehk/2026/1123/2026112301326_c.pdf) · [五粮液权益分派实施公告](https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-07-10/469435ce-3d6d-4b42-8691-75b03f142f90.PDF) · [立讯精密中期分配相关公告](https://static.cninfo.com.cn/finalpage/2026-10-15/1225605404.PDF)

非风险警示主板日限价由交易所口径计算，前收盘价乘 0.90/1.10 并四舍五入到分。`data/test/source/ifind_validation_limits.csv` 保留 iFinD 对验证首末日、执行价接近限价和重点除息日的抽查结果。潍柴动力 2026-05-06 的 10:05 区间首价恰触涨停，2026-06-02 区间首价高于跌停 0.10 元，两个交易日的上下限均取到 iFinD 显式值。[深交所交易规则](https://www.szse.cn/lawrules/rule/trade/current/t20260424_620190.html)

公司行为另外通过发行人原公告和交易所统计交叉抽查。深交所 1 月统计表核对中联重科、格力电器，7 月统计表核对中联重科、立讯精密、比亚迪的生效日及除权参考价。交易所月报每股股息列保留三位小数。平安银行 6 月、海康威视 5 月和 8 月、潍柴动力 8 月另核对发行人实施公告。[深交所 1 月分红派息统计](https://docs.static.szse.cn/www/market/periodical/month/W020260204330568339367.html) · [深交所 7 月分红派息统计](https://docs.static.szse.cn/www/market/periodical/month/W020260806351614974469.html) · [平安银行 6 月实施公告](https://static.cninfo.com.cn/finalpage/2026-06-05/1225352449.PDF) · [海康威视 5 月实施公告](https://disc.static.szse.cn/disc/disk03/finalpage/2026-05-14/d6472a83-bece-45ec-ae39-c2e1c4690281.PDF) · [海康威视 8 月实施公告](https://static.cninfo.com.cn/finalpage/2026-08-12/1225468251.PDF) · [潍柴动力 8 月实施公告](https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-08-07/ac0611c6-068b-48e3-95bf-91c1d9036775.PDF)

双汇发展 4 月和潍柴动力 10 月的每股金额、除息日、到账日及无送转均与实施公告相符。[双汇发展实施公告](https://static.cninfo.com.cn/finalpage/2026-04-21/1225126619.PDF) · [潍柴动力 10 月实施公告](https://static.cninfo.com.cn/finalpage/2026-10-17/1225608127.PDF)
