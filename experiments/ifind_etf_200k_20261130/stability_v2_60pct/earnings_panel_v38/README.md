# ETF 业绩公告归档与训练资料就绪检查

一个思路 agent 固定披露时间、公告修订和缺失值口径。两个 GPT-6.1 Terra 子 agent 分别采集及验收六个分片。范围为十只 ETF 的 40 份训练期历史报告中出现过的 1,311 只沪深持仓股票。报告只有在真实披露之后才用于选定当时可见的组合。 [持仓来源及训练范围](../holdings_earnings_scope_v37/README.md)

1,311 家公司的业绩预告及快报各查询一次，共 2,622 个查询均完成，保留 3,147 条实际披露日在 2024–2025 年内的记录。采集器另计数剔除了 566 条截止日后才披露的响应；这些正文没有写入本地。每家公司只有在两次查询均成功后才写入完整归档，成功零记录与失败或未完成分开。并发共享供应商账户发生登录状态错误后改为单会话串行，已从已有缓存补完。 [分片一至三与尝试日志](exec01_final_manifest.json) [分片四至六的独立验收](exec02_audit_results.json) [总清单](readiness_manifest.json)

## 按真实披露时点对齐

无可靠日内发布时间时，披露之后第一个交易日收盘才允许生成信号，最早在下一交易日开盘。每个 ETF-交易日只使用当时最新的已披露持仓。三段共 3,580 个 ETF-交易日的持仓重量均达到 90% 的双接口查询覆盖要求。折内行情检查只核验可成交的两端开盘及至少五只同行比较基金是否存在，没有计算未来收益。

| 训练区段 | 当时持仓内的供应商公告记录 | 不同公司与报告期组合 | 实际披露日 | 有可比开盘与至少五只同行的信号日 |
| --- | ---: | ---: | ---: | ---: |
| 2024 年下半年 | 210 | 208 | 41 | 34 |
| 2025 年上半年 | 783 | 663 | 73 | 55 |
| 2025 年下半年 | 352 | 349 | 54 | 45 |

这些计数反映供应商资料和行情可用性。两端查询成功不足以验证公告原文、方向和版本。与上轮人工核验样本按公司、披露日、报告期及类型精确对上的只有 8 条。1,345 条持仓内候选中，960 条预告有供应商提供的上下限字段，占 71.38%。其余 385 条为快报，接口提供每股收益或营业利润口径，研究所需的归母净利润及可比上年数需要从原文取用。同行数量的原始检查中，军工和医药各有一只 ETF 的已映射同行不足五只。后续同报告期的同向公告不会重复形成事件，缺失样本不能作为无事件对照。 [逐日权重覆盖](query_weight_coverage.csv) [持仓内候选记录](held_provider_candidates.csv) [区段汇总](readiness_by_fold.csv)

## 首段官方目录复核

重新取得 2024 年 7 月 12 日至 12 月 31 日的巨潮业绩相关目录，共 12 个查询段、38 页，查询合计 878 条全市场标题。匹配 1,311 只股票后有 258 份候选目录记录；再按当时最新已披露组合、训练区段及公告类型筛出 204 份。对公司、披露日及类型去重后，两个渠道匹配 202 个键，目录独有 1 个键，供应商独有 8 个键。目录独有的文件由中信证券披露，业绩主体为华夏基金。这类情况需要按原文辨认报告主体。 [分页证据](../earliest_official_v38/page_log.csv) [有持仓关联的原文目录](earliest_fold_official_documents.csv) [两个渠道的键差异](earliest_fold_source_comparison.csv)

204 份候选原文及可提取文本均已归档，PDF 和文本的哈希逐份核对。135 份文本包含常见的完整归母净利润表述，这一文字匹配不用于计算可评分率。数值仍须分清本期、上期、原公告与更正后的口径，并核实报告主体。 [原文归档索引及哈希](../earliest_official_v38/official_documents/archive_results.csv) [原文归档清单](../earliest_official_v38/official_documents/archive_manifest.json)

归母净利润方向的原文可评分覆盖仍须达到预设的 80%。本轮没有计算事件收益、训练或冻结规则，也没有打开 2026 年 ETF 验证分区。

```powershell
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_collect_earnings_panel_v38 --shard 0
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_earnings_panel_readiness_v38
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_collect_earliest_official_v38
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_earliest_source_overlap_v38
.venv-paper/Scripts/python.exe -m experiments.ifind_etf_200k_20261130.pm_archive_earliest_earnings_documents_v38
```

采集命令对 0 至 5 依次运行。已经成功的公司从已验归档恢复。
