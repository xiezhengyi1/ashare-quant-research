# 2026-12-01 A 股日线来源

- 采集始于北京时间 2026-12-01 23:33，已过两地当日收盘时点。使用同花顺 iFinD `get_security_indicators` 查询 2026-12-01 当天 300308.SZ、688825.SH 不复权开、高、低、收和前收参考价，响应中五项复权方式均标为“不复权”。另以同一接口明确查询当日涨停价、跌停价和行情端证券简称、停牌原因、上市状态。 [同花顺 iFinD](https://www.51ifind.com/)
- iFinD `security_highfreq_quotes` 实时快照分别标记北京时间 17:00:12（300308.SZ）、16:29:49（688825.SH），其开、高、低、最新价均与日频数据一致，并提供精确到股的总股本。两只股票的当日前收参考价均等于 11 月 30 日同口径收盘价，涨跌停均等于此前收的 120% 和 80% 按分四舍五入。两只股票均有当日开盘价，行情简称无 ST，开盘价均未触及涨跌停。 [同花顺 iFinD](https://www.51ifind.com/)
- 通过 iFinD `search_notice` 检索两只证券 2026 年 1 月 1 日至 12 月 1 日的相关公告，并核对前收参考价。未发现 12 月 1 日实施的现金分红、送股或资本公积转增，故两只证券的 `cash_dividend_per_share=0`、`share_multiplier=1`。中际旭创 2026 年半年度 A 股分红已于 10 月 12 日实施，长鑫科技半年报明确记载半年度无分配或转增预案。 [中际旭创 A 股权益分派实施公告](https://static.cninfo.com.cn/finalpage/2026-09-28/1225584867.PDF) · [长鑫科技半年报](https://static.cninfo.com.cn/finalpage/2026-08-29/1225529543.PDF) · [长鑫科技公告检索](https://www.cninfo.com.cn/new/fulltextSearch?keyWord=688825)
- `spot.csv` 合并两只证券，首列 `code` 为六位证券代码，其余列沿用 round10 单证券 CSV，`date` 格式为 `YYYY-MM-DD`，价格及每股现金红利单位为人民币元。
