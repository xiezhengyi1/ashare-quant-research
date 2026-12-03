# 归母利润公告的原文核验

研究范围沿用训练期已公开的 10 只 ETF 持仓和三个半年区段。一个思路 agent 固定了收益观察前的公告口径。两个 GPT-6.1 Terra 子 agent 分别实现原文提取和独立盲审，盲审标签在和解析器比对前固定。巨潮目录和 Baostock 候选键互核；方向只能来自官方原文。 [训练范围及上轮归档](../earnings_panel_v38/README.md)

## 时间和版本

独立脚本复核 2024 年下半年 204 份原文的全部时点。披露后首个交易日收盘产生信号，下一交易日开盘进场；五个交易日的开盘到开盘观察区间为 `t+1` 至 `t+6`。每折最后六个信号日超出该折，安全信号截止日分别为 2024-12-23、2025-06-20 和 2025-12-23。 [独立时序核验](../official_audit_v39/timing_check.json)

冻结的 23 份人工复核包括 21 份可评分公告和两个排除案例。600030 披露的是子公司华夏基金业绩，600188 快报的原版本在同日更正后被替代。初版机器和人工在 17 份上一致，冻结候选在 21 份上一致，其中 19 份方向和报告期同时吻合，两个排除案例处理吻合。其余两份人工可判，机器保留未知。这个样本用于检查提取过程，整体错误率仍需更大样本评估。 [人工原文和证据](../official_audit_v39/manual_review_notes.md) [初版逐份对照](../official_audit_v39/parser_comparison_initial.csv) [冻结候选逐份对照](../official_audit_v39/parser_comparison.csv)

2024 年下半年两数据源按证券、披露日和类型对不上八个 Baostock 键。查回同证券同日上市公司披露后，其中睿创微纳的经营数据公告给出了归母净利润预告，百济神州的主要财务数据公告给出了中国会计准则初步核算的本期及上年归母净利润，可用于补齐目录。其余六个键查到的相关公告涉及发电量、投资者活动、营业收入或在手订单，保留排除依据。另找到奥特维在首折前已披露的同报告期正向预告，7 月仍为正向的公告应结合此前状态去重。 [逐份原文认定](review.csv) [来源 URL 和文件哈希](targeted_originals_manifest.json)

补入两份实质公告、排除已证实的他方主体并消化同日更正后，首折候选清单为 204 份，185 份得到方向，覆盖率 90.69%。其中 179 个不同公司与报告期通过初步开盘数据及同类资产数量核对，分布于 34 个披露日。按事前 63 个交易日的实际日成交额固定对照组，以东方财富日线成交额覆盖 88 只同期有报价的候选，用同花顺 iFinD 四点对照确认显示精度内一致。10 个目标中有 8 个凑足固定 5 只同类参照，军工与医药两只缺足量同组参照。 [首折事件计数](first_fold_event_readiness.json) [固定同类对照组](fixed_peers/target_eligibility.csv) [首折描述检验协议](first_fold_description_protocol.md)

按 ETF 持仓权重聚合后，8 只可比 ETF 的有效非零信号分别为 3 至 18 天，沪深 300 ETF 最高为 18 天。没有任何一只达到每折 20 天的事前门槛，首折停在数据与样本审计阶段。本轮未计算任何收益标签或拟合交易策略，2026 年验证行情未打开。 [分 ETF 样本数](first_fold_sample_counts.csv) [逐日可用性](first_fold_daily_availability.json)

## 2025 年目录

巨潮两组标题关键词在 28 个分段共取得 242 个通过校验的分页，返回 6,782 条标题。按当时已公开持仓筛出 1,117 份候选，上半年 784 份，下半年 333 份。4 月快报首次月查询有跨页重复且总量在分页间变动，保留原页并分成五个短窗口重取。各短窗口的总数与唯一公告号闭合。 [目录和数据哈希](../official_catalogue_2025_v39/manifest.json) [有效分页清单](../official_catalogue_2025_v39/page_log.csv)

按公告键与 Baostock 交叉核对，上半年和下半年分别对上 765、331 个键。巨潮独有的 17 个键均已核对原文。15 份为子公司业绩或债券评级、受托管理方资料。东方电气只披露净利润，归母口径仍未知。铂力特更正了归母金额和上年基准，初告和更正均为同比下降，按方向每次更新的定义不生成第二次负向事件。37 个 Baostock 独有键亦查到同证券同日披露并逐条核对。23 个键存在归母信息，含非标准标题、定性指引和经营或定期报告，仍需按类型及报告期限定。复核中航重机年报全文后，最终 10 个键只涉及收入、运营或利润总额，4 个键保留未知。 [来源差异](../official_catalogue_2025_v39/source_comparison.csv) [巨潮独有原文裁决](../official_catalogue_2025_v39/catalogue_only_originals/review.csv) [Baostock 独有原文裁决](../official_source_adjudication_2025_v39/all37_adjudication.csv)

1,117 份源 PDF 已取得。扫描件 1 份用页面复核确认为评级机构公告，其余 1,116 份可提取文字。扣除已通过原文确认的 15 份不合格记录，输入含 1,102 份。机器暂取得 948 个方向，上半年 668/771，下半年 280/331。两段的官方覆盖还须纳入标题漏检、跨日修订链和独立原文审核。预先固定 40 个分层样本及 3 个主体或修订案例，尚未比对方向。 [原件归档](../official_catalogue_2025_v39/official_documents/archive_manifest.json) [扫描件](../official_catalogue_2025_v39/catalogue_only_originals/1222448194_scan-1.png) [机器诊断](../official_catalogue_2025_v39/machine_diagnostic/summary.json) [待盲审样本](../official_catalogue_2025_v39/blind_review/manifest.json)

## 复跑

```powershell
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_collect_2025_official_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_compare_2025_earnings_sources_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_archive_2025_official_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_check_earnings_blind_v39 --initial
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_check_earnings_blind_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_first_fold_event_coverage_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_freeze_earnings_peers_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_first_fold_earnings_observability_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_prepare_2025_earnings_inputs_v39
.venv-paper/Scripts/python.exe -X utf8 -m experiments.ifind_etf_200k_20261130.pm_select_earnings_2025_blind_v39
```
