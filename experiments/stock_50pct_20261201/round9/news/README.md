# 央视财经《经济信息联播》历史标题

来源为 CCTV-2 财经每日栏目。央视官网日历调用 `NewVideo/getVideoListByColumn`，栏目 ID 为 `TOPC1451533782742171`，逐自然日查询栏目视频档案。 [栏目与播出时间](https://tv.cctv.com/lm/jjxxll/) [2024-01-02 日历数据](https://api.cntv.cn/NewVideo/getVideoListByColumn?id=TOPC1451533782742171&n=100&sort=desc&p=1&bd=20240102&mode=2&serviceId=tvcctv)

`published` 为北京时间节目播出日。栏目官网排期为每日 20:30，接口把同一期各条的 `time` 归到节目开始时间。按日聚合的回测应在次日才使用本期标题。保留日期与查询日期相同、视频链接路径也为同日、栏目标题以 `[经济信息联播]` 开头的分条视频（`mode=1`）。删除栏目标题前缀和首尾空白，按同日视频链接去重。排除整期视频、跨日视频链接和其他栏目条目。只收录标题，栏目亦会报道国内外综合新闻，交由后续因子规则匹配。

- `media_train.csv` 和 `media_test.csv` 提供 `published,headline,source`。
- `article_links_*.csv` 保存逐条央视视频网址。
- `coverage_*.csv` 按查询自然日记录状态、保留标题数、原始响应 SHA-256 和网络错误。只有 `covered` 的日期可用。其余状态表示采集或档案覆盖缺口。
- `finance_raw_*` 保存收到的非空原始接口响应。重跑复用这些响应，以重试未成功下载的自然日。若接口返回一页 100 条，整天标记 `page_limit`，避免用可能截断的数据。
- 接口现在提供的是历史档案，播出与目前档案可从官网核对，页面经过的历史增删改无法回溯验证。

训练期复现命令

```powershell
python experiments/stock_50pct_20261201/round9/news/collect_finance.py train 2024-01-01 2025-12-31
```

## 训练档覆盖

| 年份 | 自然日 | 可用日 | 归档返回空列表 | 无符合筛选条件的分条 | 保留标题 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 | 366 | 353 | 13 | 0 | 12,388 |
| 2025 | 365 | 350 | 14 | 1 | 12,315 |
| 合计 | 731 | 703 | 27 | 1 | 24,703 |

训练期无网络失败或分页截断。2025-02-11 的档案有条目，URL 日期筛选后无分条。所有缺口以逐日覆盖表为准。

`media_train.csv` SHA-256 为 `f40431895ae4a432af7821400a861dbf378c622f545b45e9e43a97ae0ced49c2`。`coverage_train.csv` SHA-256 为 `f90cc9ad3b7b24377a6734f9dc33892b005bb74f8427f8d5e6cd496bc8d8ae8d`。

## 样本外档覆盖

采集器封存后才开始下载样本外档。2026-01-01 至 2026-11-30 共 334 个自然日，321 日有符合条件的分条，共 10,730 条标题。13 日为官网接口成功响应但返回空档案，无网络失败或分页截断。空档案对应缺口，是否实际停播未核实。

`media_test.csv` SHA-256 为 `c3458221d736f8712af93f2958bf5f8ee7e28912350ab87a730ef7a417ed2833`。`coverage_test.csv` SHA-256 为 `4939d95fc43699ca0689bd83f334ba0441bd39a80d977fa316cda38a340c8a9e`。

```powershell
python experiments/stock_50pct_20261201/round9/news/collect_finance.py test 2026-01-01 2026-11-30
```
