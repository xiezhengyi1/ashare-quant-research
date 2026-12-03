# 上交所ETF历史上市披露目录

从上交所基金公告查询2021至2025年各季度的上市类公告，保留交易型开放式指数基金的上市交易公告书及对应提示性公告。795条相关披露涉及556只证券。`first_listing_disclosures.csv` 记录每只基金在该档案中的最早披露日期和原文链接。该日期用于证明当时已披露基金，启用交易规则前还需核对正式上市日期和历史行情。目录仅覆盖上交所及所列年份，不能据此认定全市场覆盖。[上交所基金公告](https://www.sse.com.cn/disclosure/fund/announcement/index.shtml)

每个季度均用一次请求取得全部记录，并核对接口总数和唯一链接数。原始单次查询保存在 `raw_quarterly`。较早探索的跨页响应存在重复及遗漏，保存在 `raw` 中供追溯。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_listings_sse
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_listing_quotes_train quotes
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.stability_listing_quotes_train terminations
```

从目录取2024年前已经披露的278只ETF，逐一下载2024–2025年日线，得到271只有交易的ETF、128,469条未复权行情。覆盖表保留了7只无交易报价和9只提早结束报价的基金。32条终止上市相关披露归档到 `termination_disclosures.csv`。例如，517060于2022年已终止上市。更宽ETF池正式用于策略前还需核对公司事件及退市后的现金结算。[上交所517060终止上市公告](https://www.sse.com.cn/disclosure/announcement/listing/c/c_20221110_5711685.shtml)
