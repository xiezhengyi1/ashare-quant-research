# 2026-09-30 至 2026-11-30 A 股数据接续调查

调查截至：2026-12-01（Asia/Shanghai）

## 结论

在不读取、计算或汇报任何 2026 个股价格、收益和赢家的前提下，已确认：

- **PIT 指数成分缺口已经可以补齐。** Baostock 对 39 个交易日逐日返回沪深300的300只、中证500的500只，二者每日互斥、并集每日800只；2026-09-30 与项目旧库 2026-09-29 的两套成员完全一致。原始快照已缓存并给出哈希。
- **OHLC、volume、amount、交易状态、ST、复权因子、显式涨跌停价均有可用接口。** iFinD 是日行情、复权因子和显式上下限价的首选；Baostock 是交易历、OHLCV/amount、`tradestatus`、`isST` 和指数成分的独立核对源。
- **尚不能把“所有执行字段已完整落地”写成完成。** 当前已完整缓存的是 PIT 成分；全市场日行情/复权/状态/限价仍需整表拉取后做字段完整度和单位核对。公司行为虽有 Baostock 与交易所公告路径，但尚未在本文件对应的本地缓存中完成全市场、按公告版本的落地。
- **公开 DoltHub 的 `final_a_stock_limit` 不能补这个缺口。** 实查其 `master` 截止 2023-06-12，`bao_a_stock_eod_info` 截止 2023-06-09；不能用于 2026。

因此，当前可以立即合入 PIT 成分；其余字段必须经过下文的发布闸门后才能进入严格执行回放。

## 字段覆盖表

| 字段 | 首选源 | 独立核对源 | 2026-09-30～11-30 证据 | 当前结论 |
|---|---|---|---|---|
| 交易日历 | iFinD/交易所日历 | Baostock `query_trade_dates`；同源 Qlib 发布包日历 | Baostock 返回 39 个交易日，首末日分别为 09-30、11-30；发布包前缀日历也确认缺口为39日 | 可补；固定为39日，不按自然日推断 |
| 原始 OHLC、volume、amount | [iFinD](https://www.51ifind.com/) | Baostock `query_history_k_data_plus`；待校验的 [investment_data 2026-11-30 发布](https://github.com/chenditc/investment_data/releases/tag/2026-11-30) | iFinD 四个预注册跨板样本返回覆盖至11-30；Baostock 00.9.40 在四样本×39交易日上 OHLC/volume/amount 均39/39非空 | 接口可补；全池整表尚未通过本地完整度闸门 |
| 复权因子 | iFinD 日频复权因子 | Baostock `query_adjust_factor`、`query_dividend_data`；发布包 `adjclose`/原始价关系 | iFinD 样本覆盖至11-30；Baostock 提供因子与除权实施字段 | 可取得；必须跨09-29锚点归一并逐次公司行为解释，不能沿用上一日因子硬推 |
| CSI300/500/800 PIT | 中证官方公告/编制规则 | Baostock 每交易日 `query_hs300_stocks`、`query_zz500_stocks` | 39个逐日快照，300+500且无交集；三次集合变化已定位；09-30与旧库09-29零差 | **已补齐并缓存**；CSI800 = 当日 CSI300 ∪ CSI500 |
| `tradestatus`、ST | 交易所风险警示公告/名录 | Baostock 日线 `tradestatus,isST` | 四个跨板样本39/39非空；[上交所风险警示板](https://www.sse.com.cn/disclosure/listedinfo/riskplate/) 与 [深交所风险警示板](https://www.szse.cn/disclosure/listed/warn/index.html) 可作公告核对 | 接口可补；全池尚未缓存；未知必须保留 NA，不能编成非 ST |
| 实际涨停价、跌停价 | iFinD 日频显式字段 | 交易所规则/公告；其他源仅作核对 | iFinD 已分别确认历史日频“涨停价”“跌停价”字段在11-30非空；自然日输出的周末/节假日为空 | 接口可补；必须按交易日整表拉取，不能用过期 DoltHub 表或仅按板块规则自行推算 |
| 公司行为 | 上交所/深交所/巨潮原公告 | Baostock `query_adjust_factor`、`query_dividend_data`；iFinD 深度资料 | Baostock 可返回公告、登记、除权实施、派付、送股上市及每股现金/送转字段；四样本2026均有结构化记录 | **仍有精确缺口**：全池事件未缓存，且 Baostock 最终记录不是公告版本历史；正式 PIT 推断必须保存原公告发布时间和更正链 |

## 已落地的 PIT 成分证据

原始文件：

`C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\raw\baostock\csi300_csi500_membership_20260930_20261130.json`

- SHA-256：`75e5487f09d2ee35f6cae95c35058426ad4701962f6025c196ef2bc1a4d3c59c`
- 来源：Baostock 00.9.40 的 `query_trade_dates`、`query_hs300_stocks`、`query_zz500_stocks`
- 日期：39个交易日，2026-09-30 至 2026-11-30
- 每日约束：CSI300=300只、CSI500=500只、交集为空、并集=800只
- 旧库衔接：2026-09-29 旧 PIT 与 2026-09-30 新快照，CSI300/CSI500 均零差异
- 集合变化只有三条：
  - CSI500：2026-10-12 为首次出现新集合的交易日，`SH600363` 调出、`SZ301297` 调入；与公开转述的中证公告“2026-10-09 收市后生效”一致。
  - CSI300：2026-10-19 为首次出现新集合的交易日，`SH601059` 调出、`SZ002294` 调入。
  - CSI500：2026-10-19 为首次出现新集合的交易日，`SH601198` 调出、`SH603083` 调入。

后两条与[上交所和中证指数关于换股吸收合并的官方公告](https://www.sse.com.cn/market/sseindex/diclosure/c/c_20260909_10831727.shtml)所述“自东兴证券、信达证券退市日起调整”一致；中证500的10月调整生效点亦被[公开转述的中证公告](https://www.jiemian.com/article/15168192.html)确认。沪深300方法文件说明定期调整在6月和12月，并允许临时调整，见[中证官方编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf)。

文件保留了 Baostock 返回的 `updateDate`，但**不把它当成生效日**：仓库既有审计已发现该字段常表现为周度刷新戳。实际区间边界取相邻交易日成员集合首次变化日，并以官方公告的收市后/退市日起生效口径核对。

## iFinD 与 Baostock 探针

探针股票固定为沪市主板、深市主板、创业板、科创板各一只，独立于任何策略候选名单；未向外部服务上传策略派生代码集合。

### iFinD

- OHLC/成交额查询返回 4 只证券共248条自然日记录，日期覆盖09-30至11-30。
- 返回中包含周末、节假日占位：有时只保留收盘字段，OHLC/amount为空。因此不能以“返回了一行”判定交易日。
- 日频复权因子覆盖至11-30。
- 历史日频涨停价和跌停价均可单独查询；周末和节假日为空。
- “交易状态”在一次组合查询中未带逐日键，“是否ST”单字段探针没有给出可接受的历史日键，故历史 ST/状态不能仅凭该两次返回放行，改由 Baostock 日键字段和交易所公告核对。

### Baostock

- 版本：00.9.40。
- 交易历：39日。
- 四个跨板样本在39日上，`open,high,low,close,volume,amount,adjustflag,tradestatus,isST` 全部39/39非空。
- `query_adjust_factor` 字段包括实施日和前/后复权因子；`query_dividend_data` 字段包括预案公告、股东大会、登记、实施、派付、送股上市日以及每股现金、送股和转增比例。
- Baostock 是合法公开接口和很有价值的独立核对源，但它不是交易所原始公告库；最终事件记录不能冒充公告时点版本。

Baostock 项目入口：[baostock/baostock](https://github.com/baostock/baostock)。

## 同源 Qlib 2026-11-30 发布包

已定位公开发布：[chenditc/investment_data 2026-11-30](https://github.com/chenditc/investment_data/releases/tag/2026-11-30)，代码版本 `1114a57210c59cf0a13d69ec07465e1e73137cbc`。

- 官方 `qlib_bin.tar.gz` 期望 SHA-256：`7f67362c5f0bd6a23749107d622807516952f27ad575dca76e2635f49ea1bb7b`
- 官方 `qlib_bin.manifest.json` SHA-256：`808a682897838083d9c284ad422ed8271841537738db26b68e2cea46e2695b73`
- 本地目录：`experiments/stock_50pct_20261201/data_audit/investment_data_2026-11-30/`
- 截至本调查写入时，manifest 已独立校验，归档仍在分块下载，**不能使用未完成的本地 tar 文件**。

该项目的指数导出代码按 `ts_index_weight` 的 `trade_date` 签名变化切区间，见 [`dump_index_weight.py`](https://github.com/chenditc/investment_data/blob/1114a57210c59cf0a13d69ec07465e1e73137cbc/qlib/dump_index_weight.py)。若底层只是月度快照，就可能滞后实际生效日；因此发布包成分必须与上述逐日 Baostock 文件及官方公告逐日比较，不能直接称为 PIT。

其 [`final_a_stock_limit` 文档](https://github.com/chenditc/investment_data/blob/1114a57210c59cf0a13d69ec07465e1e73137cbc/docs/final_a_stock_limit.md)说明了限价生成和 Tushare 覆盖逻辑，但公开 DoltHub 主表实际只到2023年，故此表不构成2026接续证据。

## 点时与标准化规则

1. **日线可用时点**：交易日 `t` 的 OHLCV/amount、因子、状态、限价在 `t` 收盘后才可用于信号；最早于 `t+1` 开盘执行。
2. **交易日判定**：必须同时满足官方/核对交易历为交易日，并按证券状态解释 OHLCV 缺失；iFinD 的自然日占位不算交易。
3. **停牌与缺失**：`tradestatus` 为停牌或应有交易却缺少必要字段时，当日不可交易；不以前值填充 OHLC、限价或状态。
4. **单位**：原始源按其声明保存。项目规范化层再转换为既有口径（amount=千元；volume与factor的既有定义），同时保留源字段、源单位和转换公式。不同源未完成单位核对前不拼接。
5. **复权**：保存原始 OHLC 和源复权因子；跨09-29锚点按相对因子归一。因子跳变必须能由除权除息、送转、配股、拆并股等事件解释，否则隔离该证券日期。
6. **PIT 成分**：区间从官方生效交易日起算；“公告日”“收市后生效”“退市日起”分别解析，不能统一加一天。`updateDate` 仅作来源元数据。
7. **ST/风险警示**：有效日从公告明确的实施交易日起算；名称含 ST 只能作为核对，不能代替日键状态。
8. **限价**：优先用 iFinD 显式上下限价。首日、复牌、风险警示和无价格涨跌幅限制等特殊日保留显式状态；不得只按10%/20%公式推断。
9. **公司行为**：执行账本分别使用登记日、除权除息日、派付日、送股上市/可交易日。若公司行为被用作特征，则只能使用当时已公开的公告版本；最终实施结果不能回填到公告前。
10. **开盘可成交性**：日线只能证明日内有报价/成交，不能证明开盘排队可成交。没有集合竞价/分钟数据时，严格执行回放必须把开盘封板、停牌和缺少开盘价视为不可成交，而不能声称模拟了真实队列。

## 网络升级与冲突处理

按字段采用固定来源层级，不做自动兜底：

1. **iFinD 官方授权接口**：OHLCV/amount、复权因子、显式上下限价的主源。
2. **中证、上交所、深交所、巨潮原公告**：交易日历、指数生效日、风险警示、上市退市、公司行为及更正链的权威源。[上交所公开数据目录](https://www.sse.com.cn/market/publicdata/)明确提供市场日历、风险警示、分红/送股等入口；深市原公告从[深交所披露页](https://www.szse.cn/disclosure/listed/notice/index.html)及[巨潮资讯](https://www.cninfo.com.cn/new/disclosure)取证。
3. **Baostock**：逐日交易历、OHLCV/amount、状态/ST、指数成员和公司行为的独立核对；不能覆盖官方原公告。
4. **investment_data 发布包**：通过官方发布资产哈希后作为批量运输层；成分和限价仍要分别经过 PIT/日期覆盖审计。
5. **过期或非版本化整表**：只记录缺口，不进入规范化数据；不得静默用公式、前值或另一来源覆盖。

冲突时保存两份原始记录及来源时间戳，不就地覆盖：

- OHLCV/amount 差异超过最小价格单位或明确单位换算误差：隔离并查第三源。
- 因子变化无公司行为解释：隔离。
- PIT 日期与公告冲突：以官方明确生效口径为准；若公告无法取回，标记“待权威确认”，不后移或前移猜测。
- ST/限价缺失：设为未知并禁止开新仓，不能填0或由简称猜测。

## 发布闸门

规范化测试 provider 只有同时满足以下条件才能放行：

- 日历恰为39个交易日，和旧库 2026-09-29 无重复/断日。
- 每日 CSI300=300、CSI500=500、交集=0、CSI800并集=800；三次临时调整日期与公告一致。
- 对每日有效 PIT 成员，原始 open/high/low/close/volume/amount/factor/status 全部有值；停牌以显式状态解释，不能把缺值当停牌。
- 每个拟成交证券日必须有明确上限价、下限价和 ST/特殊日状态；未知即不可开仓。
- 每次因子跳变与公司行为逐项对账；现金、送转、拆并、配股和换股吸收合并分别入账。
- 发布包完整文件的 SHA-256 必须等于官方哈希；未完成分块文件不得解包或使用。
- 所有核查只输出覆盖、日期、字段、计数和哈希；不计算或报告2026收益、价格表现或赢家。

## 尚需完成的最小工作

1. 完成 `qlib_bin.tar.gz` 下载并校验官方 SHA-256；只检查结构、字段、日期和 PIT 差异，不读表现。
2. 以全市场日期/板块条件批量获取 iFinD 或公开整表，禁止把策略候选名单发送给外部服务；本地再与候选代码匹配。
3. 对全市场/PIT成员统计 OHLCV、amount、factor、`tradestatus`、`isST`、up/down limit 的非空覆盖率和异常日期。
4. 从交易所/巨潮原件建立公司行为版本表，补齐公告、登记、除权、派付、到账可交易、退市/合并条件与对价；保存公告发布时间和更正链。

