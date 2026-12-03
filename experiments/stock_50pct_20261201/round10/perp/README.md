# 币安 USDⓈ-M 永续合约 15 分钟成交 K 线

数据来自币安 Data Vision 的 `data/futures/um/{monthly,daily}/klines`。八至十月使用 UTC 月档，十一月使用 UTC 日档。下载脚本 `python download.py` 校验官方 SHA-256，要求每个合约从上市到北京 2026-11-30 23:45 的开盘时间连续且唯一。币安 `fapi` REST 返回 HTTP 451，本次采用官方历史归档。 [币安公开数据说明](https://github.com/binance/binance-public-data)

| 合约 | 币安公告的上市时间（北京时间） | 合约跟踪标的 |
| --- | --- | --- |
| ZHONGJIUSDT | 2026-08-14 10:00 | 中际旭创 H 股，HKEX:3308 |
| CXMTUSDT | 2026-08-18 13:00 | 长鑫科技，SSE:688825 |

区间从各合约上市时刻起。 [ZHONGJIUSDT 上市公告](https://www.binance.com/en/support/announcement/detail/343eff2647754fb1bd0664bba24e9a36) · [CXMTUSDT 上市公告](https://www.binance.com/en/support/announcement/detail/0872245db74c4daaabd4f11984ba52c1)

CSV 列为 `open_time`（UTC Unix 毫秒）、`close`（USDT 成交收盘价）、`volume`（基础资产成交量）。取北京 15:00 和 09:15 已完成 K 线的收盘价时，分别按北京 14:45 和 09:00 的开盘时间定位。
