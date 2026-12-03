# 币安 USDⓈ-M 永续成交 K 线

`open_time` 为 Unix 毫秒，窗口为北京时间 2026-12-01 09:00:00 至 09:15:00（右开），即 UTC 01:00:00 至 01:15:00（右开）。官方记录开盘时间为 1796086800000，收盘时间为 1796087699999。币安 `/fapi/v1/klines` 逐笔成交 K 线的 `close` 为收盘成交价（USDT），`volume` 为基础资产成交量。核对每个合约 15 根完整 1 分钟 K 线，末根收盘价、累计成交量及成交笔数均与 15 分钟 K 线一致，两合约成交量均为正。

标准 API 主机返回 HTTP 451，同日 Data Vision 日归档当时返回 HTTP 404。以下响应由币安官方网页域名的同一 USDⓈ-M REST 路径返回。

- [ZHONGJIUSDT 15m](https://www.binance.com/fapi/v1/klines?symbol=ZHONGJIUSDT&interval=15m&startTime=1796086800000&endTime=1796087699999&limit=1)
- [ZHONGJIUSDT 1m](https://www.binance.com/fapi/v1/klines?symbol=ZHONGJIUSDT&interval=1m&startTime=1796086800000&endTime=1796087699999&limit=15)
- [CXMTUSDT 15m](https://www.binance.com/fapi/v1/klines?symbol=CXMTUSDT&interval=15m&startTime=1796086800000&endTime=1796087699999&limit=1)
- [CXMTUSDT 1m](https://www.binance.com/fapi/v1/klines?symbol=CXMTUSDT&interval=1m&startTime=1796086800000&endTime=1796087699999&limit=15)
