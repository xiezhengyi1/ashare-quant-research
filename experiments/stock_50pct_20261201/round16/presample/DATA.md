# 中际旭创补样分钟行情

通过 [BaoStock 公共数据接口](https://pypi.org/project/baostock/0.9.4/) 查询 `sz.300308`。PyPI 客户端版本为 0.9.4，查询区间为 2026-01-05 至 2026-08-18（含端点），频率为 `5`，复权标记为 `3`（不复权）。原始请求和提取步骤见 `fetch.py`。

| 文件 | 内容 |
| --- | --- |
| `minute_baostock_sz.300308.csv` | 原始字段，151 个交易日、7,248 根 5 分钟线。 |
| `calendar_baostock.csv` | 同区间 BaoStock 日历，`is_trading_day=1` 为交易日。 |
| `minutes.csv` | 每个交易日的 `date,confirm,fill,volume`，共 151 行。 |

BaoStock 使用北京时间和区间结束标签。每个交易日的 48 根线按 09:35 至 11:30、13:05 至 15:00 的顺序逐根核对。日期与 BaoStock 日历及项目存档 `data_audit/investment_data_2026-11-30/metadata/calendars/day.txt` 的对应区间逐日一致。

`confirm` 取 10:00 结束线的收盘价。`fill` 取 10:10 结束线的开盘价，对应 10:05 开始的区间。价格单位为元。`volume` 为同一根 10:10 结束线的成交股数，整段成交量在 10:10 后可知。

| 文件 | SHA-256 |
| --- | --- |
| `minute_baostock_sz.300308.csv` | `97b5e0080e2080ddac03f3039727b98dcf213c2989b8e85a42136aa65b977c71` |
| `calendar_baostock.csv` | `06b2528a29b815018f2aa7c957861ded77d6ca55ce4480f3f77eae784727bf35` |
| `minutes.csv` | `2746b3c4abe5759a1c9d331ce2e14f7df47328d9b94d48d63574e42e3d68a30b` |
