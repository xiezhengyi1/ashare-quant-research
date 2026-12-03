# 2026-12-02 行情来源

BaoStock `query_history_k_data_plus` 以 `frequency=5`、`adjustflag=3` 拉取不复权原始行情。两只股票各 48 根。时间字段为北京时间 K 线结束时刻，成交量为股，成交额为元。主表使用 10:00 和 10:30 结束的收盘价作为确认价，使用 10:10 和 10:40 结束的开盘价与该根成交量作为 10:05 和 10:35 回放输入。前 30 分钟 VWAP 用前六根的成交额合计除以成交量合计。 [BaoStock](https://github.com/baostock/baostock)

iFinD 日行情返回显式涨跌停价。两源的 12 月 2 日昨收与 BaoStock 12 月 1 日收盘一致，两只股票的 iFinD 日复权因子在这两天相同。BaoStock 除权因子事件接口在两天区间无记录。BaoStock 2026 年权益分派表中，中际旭创两次派息均早于 12 月 2 日，长鑫科技无记录。两股当日每股现金分红为 0 元，股数倍数为 1。 [iFinD](https://www.51ifind.com/) · [中际旭创半年度 A 股权益分派实施公告](https://static.cninfo.com.cn/finalpage/2026-09-28/1225584867.PDF)

iFinD 的五分钟行情提供交叉核对文件。300308 在 10:10 结束的一根，BaoStock 报开盘 501.87 元、成交量 1,614,272 股，iFinD 报 501.80 元、1,603,972 股。两只股票的主表分钟字段统一使用既有历史回放的 BaoStock 口径。
