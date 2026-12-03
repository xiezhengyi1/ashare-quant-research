# A 股 / 中国股票回测数据集清单（实测版）

**作者**：research-scout ｜ **日期**：2026-09-30 ｜ **任务**：task-2

## 阅读约定

本文严格区分两类断言，请勿混用：

- ✅ **[实测]** — 我在本机用 `Invoke-WebRequest` / Python 直接请求接口、下载文件、解包读取或调用库得到的**一手证据**。附命令或返回片段。
- 📚 **[资料]** — 仅来自文档/论文/网页，我未复现。附 URL。

复现环境：`C:\Python314\python.exe`（3.14.3, pandas 3.0.1）、`qlib\.venv\Scripts\python.exe`（3.12.12）。
实测产物留在 `research\_probe\`（含下载的官方 dump 与 CSVs），可复核。

---

## 0. 结论先行（决策要点）

| 问题 | 结论 | 依据 |
|---|---|---|
| 官方 qlib dump 是不是截止 2020-09-25？ | **不是「价格」截止，是「CSI300 成分股清单」截止**。价格日历到 **2022-12-30**；但 `instruments/csi300.txt` 的 300 条记录 end date 全部 = 2020-09-25 | ✅ 实测解包 |
| 有没有现成的、更新到 2026-09 的 qlib 数据集？ | **有**。`chenditc/investment_data` release tag = `2026-09-29`，原生 qlib bin 格式，每日自动更新 | ✅ 实测 |
| 历史指数成分股（PIT）能免费拿到吗？ | **能，且有两个独立免费源**：baostock + unliftedq/index-constitution | ✅ 实测调用 |
| 本项目该怎么做数据？ | 见 `ROADMAP.md` §A | — |

---

## 1. 官方 Qlib 数据 dump

### 1.1 下载入口（已变更，注意）

📚 官方文档指引 → ✅ 实测源码：

qlib 现在的下载地址由 [`qlib/tests/data.py`](https://raw.githubusercontent.com/microsoft/qlib/main/qlib/tests/data.py) 定义，**不再是旧文档里的阿里云 OSS**：

```python
class GetData:
    REMOTE_URL = "https://github.com/SunsetWolf/qlib_dataset/releases/download"
    # 默认 dataset_version = "v2"；若 v2 无该文件则回退到 "latest"
    # 文件名 = f"{dataset_version}/qlib_data_{region}_{interval}_{qlib版本或'latest'}.zip"
```

✅ **[实测]** `scripts/get_data.py` 实测仅 175 字节，只是 `fire.Fire(GetData)` 的薄壳，所有逻辑在 `qlib/tests/data.py`。

### 1.2 最新 release 与资产

✅ **[实测]** `GET https://api.github.com/repos/SunsetWolf/qlib_dataset/releases?per_page=20`：

| tag | published | 关键资产 |
|---|---|---|
| **v3** | 2024-05-22 | `qlib_data_cn_1d_latest.zip` (229.6 MB), `qlib_data_hs300_5min_latest.zip` (1.97 GB), `qlib_data_us_1d_latest.zip` |
| v2 | 2024-05-22 | `qlib_data_cn_1d_latest.zip` (187.4 MB), `qlib_data_cn_1min_latest.zip`, **`qlib_data_pit_1d_latest.zip`**, `csv_data_cn.zip` |
| v0 | 2024-05-22 | **`csi300_weight.zip`** (2.7 MB), `CSI300_graph.h5`, `qlib_csi300_stock2concept.npy`, `rl_data.zip` |

> 注：所有资产的 `updated_at` 都是 2024-05-22（仓库迁移时统一重传），不代表数据新鲜度，必须看文件内容。

### 1.3 ⭐ 实际覆盖区间（下载解包实测）

✅ **[实测]** 下载 `v3/qlib_data_cn_1d_latest.zip`（**240,739,135 字节**），Python `zipfile` 解包：

```
entries: 34952
calendars/day.txt         : 5491 行,  1999-11-10 → 2022-12-30
instruments/all.txt       : 4368 行,  4280 行的 end date = 2022-12-30（max = 2022-12-30）
instruments/csi300.txt    : 820 行
   → TOP end dates: {'2020-09-25': 300, '2017-06-09': 30, '2016-12-09': 30, ...}
   → MAX end date  = 2020-09-25        ⚠️
instruments/csi500.txt    : 2017 行
instruments/csi100.txt    : 246 行
```

**关键结论（纠正项目前提）**：

- 官方 dump 的**价格数据到 2022-12-30**，不是 2020-09-25。项目现有 dump（3875 只 / 2020-09-25）是更老的版本（v2 或 0.6.1 系）。
- 但 **`instruments/csi300.txt` 的股票池在 2020-09-25 之后为空**——820 行里恰好 300 行的 end date 就是 2020-09-25，且 max end date 就是它。
- 后果：任何用 `instruments: csi300` 的 qlib workflow，在 2020-09-25 之后 **universe 为空 / 静默退化为全 0**。这几乎肯定是项目"截止 2020-09-25"这一描述的真正来源。
- 即便用最新 v3，相对 2026-09-30 仍**落后约 3.75 年**。

### 1.4 官方附带的 CSI300 权重（实测不可用）

✅ **[实测]** 下载 `v0/csi300_weight.zip`（2,876,935 字节），内含 818 个 `features/<symbol>/csi300_weight.day.bin`（qlib float32 bin 格式）。用 v3 日历解码得：

```
start calendar idx: min 0 (1999-11-10)  max 3993
series length: min 2  max 3995
LATEST last-date = 2016-11-09        ⚠️
```

→ **只到 2016-11-09，对 2017+ 回测完全无用**。

### 1.5 质量警告

📚 qlib 在 `examples/benchmarks/README.md` 中自己注明（我实测抓取到该段）：

> 复现基准请使用 **v1** 数据集；新版本默认 **v2**，数据采集自 YahooFinance API（"not very stable"），v1/v2 结果可能有差异。

📚 且 `qlib/tests/data.py` 源码里有：
> `"The data for the example is collected from Yahoo Finance. Please be aware that the quality of the data might not be perfect."`

→ **官方 dump 的 A 股数据实际来自 Yahoo，不是权威 A 股源**，不适合作为严谨 A 股的最终依据。

---

## 2. ⭐ chenditc/investment_data（推荐主数据集）

众包 + 多源交叉校验的 A 股日频数据集，**原生 qlib bin 格式**，GitHub Release 每日更新。

- 仓库：https://github.com/chenditc/investment_data
- 中文说明：https://raw.githubusercontent.com/chenditc/investment_data/master/docs/README-ch.md
- 字段/合并逻辑：https://raw.githubusercontent.com/chenditc/investment_data/master/docs/final_a_stock_eod_price.ch.md
- 原始数据（Dolt）：https://www.dolthub.com/repositories/chenditc/investment_data

### 2.1 时效性

✅ **[实测]** `GET https://api.github.com/repos/chenditc/investment_data/releases/latest`：

```
TAG: 2026-09-29        PUBLISHED: 2026-09-29T09:18:40Z
ASSETS:
  qlib_bin.tar.gz            540.6 MB   downloads=580
  qlib_bin.manifest.json        ~2 KB    downloads=194
```

✅ **[实测]** 下载并解码 `qlib_bin.manifest.json`：

```json
{"release_tag":"2026-09-29","target_trade_date":"2026-09-29",
 "future_start_date":"2026-09-30","future_end_date":"2026-12-31",
 "archive_size_bytes":566855613,
 "archive_sha256":"sha256:0756a5b7e32842c0f03f098f5483de39074ab3768cda6cc6a10fd0664b6213f65",
 "image_digest":"sha256:499bf932b7b967b6e5a06d120577a3fbed9d4fcf851dc0f6a1564d052e129f4e"}
```

→ **`target_trade_date` 正好是项目想要的 2026-09-29**，并提供 sha256 可校验。

### 2.2 覆盖区间与字段（DoltHub SQL API 实测）

✅ **[实测]** `https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master?q=<SQL>`：

```
DESCRIBE final_a_stock_eod_price
  tradedate(date) symbol(varchar) high low open close adjclose volume amount  ← 9 字段
SELECT COUNT(*) FROM final_a_stock_eod_price          → 18,515,635 行
SELECT MIN(tradedate) FROM final_a_stock_eod_price    → 1990-12-19
SELECT MAX(tradedate) FROM final_a_stock_eod_price    → 2026-09-29
```

| 项目 | 值 |
|---|---|
| 覆盖区间 | **1990-12-19 → 2026-09-29**（35 年） |
| 频率 | 日频（1d） |
| 字段 | open / high / low / close / **adjclose** / volume / amount |
| 复权 | ✅ 有 `adjclose`（复权口径已内置） |
| 行数 | 18,515,635 |
| 格式 | qlib bin（`tar -zxvf ... --strip-components=1` 即用） |
| 免费 | ✅ 完全免费，无需 token |
| 反爬 | 无；GitHub Release 下载 |

#### ⚠️ 两个口径的差异（重要，别混淆）

我测的是 **Dolt 原始价格表**；项目里 data-builder 实际解包 **`qlib_bin.tar.gz`** 后测的是 **qlib bin 导出物**。两者不同，且**都对**：

| 口径 | 日历起点 | 股票数 | 说明 |
|---|---|---|---|
| Dolt `final_a_stock_eod_price`（我实测） | 1990-12-19 | 18,515,635 行 | 原始全量价格表 |
| **qlib bin 导出（data-builder 实测）** | **2000-01-04 → 2026-09-29** | **6163 只** | 实际用于回测的口径；含 PIT 指数成分文件 |

**为什么 qlib bin 的股票数（6163）比 `ts_a_stock_list`（5023）多？** 因为 `ts_a_stock_list` 只来自 tushare 的股票列表（且 delist 元数据陈旧），而 **qlib bin 的 instrument 集合来自 Wind 底稿**，包含大量已退市 / 长期停止更新代码的老股票。

→ ✅ **这进一步支持 §2.3 的结论**：**用 bin 出版本（6163 只）能拿到比 stock list 更完整的退市股覆盖**，做无幸存者偏差回测更可靠；但**不要指望 `delist_date` 元数据准确**，仍应以"某日是否有 bar"定义可交易集合。

### 2.3 ⚠️ 退市股 / 幸存者偏差（重要保留意见）

✅ **[实测]** `ts_a_stock_list` 表：

```
SELECT COUNT(*), SUM(CASE WHEN delist_date IS NOT NULL THEN 1 ELSE 0 END) FROM ts_a_stock_list
  → n = 5023, delisted = 189
最新 5 条退市记录： delist_date 最大 = 2022-07-13
```

**解读（请不要误读为"数据有幸存者偏差"）**：

- **价格表包含已退市股票**（底稿来自 Wind 初始导入，最早到 1990-12-19），所以做回测**不会**因为"只有今天的活票"而系统性高估收益。
- 但 **`ts_a_stock_list` 的 `delist_date` 元数据在 2022-07 之后是缺失/陈旧的**（A 股 2024–2025 有明显退市潮，这里一条都没有）。用 5023 只 × 189 退市去反推"历史上的可交易股票池"会**低估幸存者偏差的严重性**。
- **正确用法**：不要用 stock list 定义股票池，而应把 `final_a_stock_price` 中"某日有 bar"作为当日可交易标志（point-in-time 自动成立，且天然排除退市/停牌）。

📚 构建方式（来自官方中文文档，我未复现）：Wind 为基准，tushare / caihui / yahoo 交叉验证；因 Wind 与 tushare 的 adjclose 口径不同，采用"链接日期"（link date）计算 `adj_ratio = link_adj_close / w_adj_close`，再用 `ts_adj_close / ts_adj_ratio` 拼接。见 [final_a_stock_eod_price.ch.md](https://raw.githubusercontent.com/chenditc/investment_data/master/docs/final_a_stock_eod_price.ch.md)。

📚 每日更新管线为 GitHub Actions + tushare token（维护者提供）。

---

## 3. 东方财富接口（本项目主数据源）

✅ **[实测]** 全部于 2026-09-30 实请求。

### 3.1 `push2his` 日线 K 线 — 可用 ✅

```
GET https://push2his.eastmoney.com/api/qt/stock/kline/get
    ?secid=1.600519&fields1=f1,f2,f3,f4,f5,f6
    &fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61
    &klt=101&fqt=1&beg=20260901&end=20260930
→ HTTP 200, 2002 bytes
```

返回（节选）：

```json
{"rc":0,"data":{"code":"600519","market":1,"name":"贵州茅台","dktotal":6015,
 "preKPrice":1299.52,
 "klines":["2026-09-01,1295.00,1299.56,1307.99,1286.10,32664,4242440861.00,1.68,0.00,0.04,0.26",
           "2026-09-02,1302.80,1297.50,1303.00,1291.20,20308,2634084231.00,0.91,-0.16,-2.06,0.16", ...]}}
```

字段顺序（`f51..f61`）：`日期, 开, 收, 高, 低, 成交量(手), 成交额(元), 振幅%, 涨跌幅%, 涨跌额, 换手率%`。
`fqt`：`0`=不复权、`1`=前复权、`2`=后复权。`klt=101` = 日线。`dktotal=6015` = 该股全历史 bar 数。

**结论**：东财日线**今天仍在正常服务**，且能回溯全历史（600519 有 6015 根），是可行的自建主源。

### 3.2 `push2` 全 A 快照列表 — 可用 ✅

```
GET https://push2.eastmoney.com/api/qt/clist/get?pn=1&pz=3&po=1&np=1&fltt=2&invt=2&fid=f3
    &fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23
    &fields=f12,f13,f14,f2,f3,f4,f5,f6,f7,f15,f16,f17,f18
→ HTTP 200, total = 5562
```

`f12`=代码 `f13`=市场 `f14`=名称 `f2`=最新价 `f3`=涨跌幅 …（`N力勤` 等新上市股也在内）。

⚠️ **`clist` 是「当前」快照，只含今天还在交易的股票，已退市股不会出现。** 用它定义历史股票池 = 直接引入幸存者偏差。

### 3.3 指数成分股接口 — 部分可用

✅ **[实测]** `push2` 的 `fs=b:MK0300`（传说中的沪深300 成分入口）**返回 502 Bad Gateway**，不可用。

✅ **[实测]** 但 `datacenter-web` 的成分股报表可用：

```
GET https://datacenter-web.eastmoney.com/api/data/v1/get
    ?reportName=RPT_INDEX_TS_COMPONENT&columns=ALL&pageSize=2&pageNumber=1
→ 200 {"result":{"pages":2465,"count":4930,"data":[
    {"SECUCODE":"000001.SZ","TYPE":"1","WEIGHT":0.44,"MAXTRADEDATE":"2026-09-29 00:00:00",
     "INDUSTRY":"银行Ⅱ","REGION":"深圳市","PE":4.29,"TOTAL_SHARES":194.06,"FREE_CAP":2202.55,...},
    {"SECUCODE":"000001.SZ","TYPE":"6","WEIGHT":null, ...}]}}
```

- ❌ 用 `filter=(INDEX_CODE="000300")` → `{"success":false,"message":"INDEX_CODE列不存在","code":9501}`（没有 INDEX_CODE 列，别照抄网上的写法）
- ✅ 改用 `TYPE` 过滤：**`(TYPE="1")` → count = 300**（沪深300，**带 WEIGHT 权重**）；**`(TYPE="6")` → count = 500**（中证500，`WEIGHT` 为 null）
- `MAXTRADEDATE` = `2026-09-29`，与项目目标日期一致
- 额外好处：同表带 `INDUSTRY` / `PE` / `FREE_CAP` / `TOTAL_SHARES`，可直接做行业与市值中性化
- ⚠️ **只有当前快照，无历史成分**。`filter=(TYPE="1")(MAXTRADEDATE='2026-09-29')` 与不筛日期返回同一结果。

---

## 4. ⭐ 历史指数成分股（CSI300 / CSI500 时点成分）—— 核心问题

**结论：能免费获得，且有两个可互相交叉验证的独立来源。我已用 pandas 重建 PIT 股票池并以成员数校验。**

### 4.1 来源 A：baostock（最推荐）

- PyPI：https://pypi.org/project/baostock/ ｜ 官网：http://baostock.com/
- ✅ **[实测]** PyPI 最新 **v0.9.4，last upload 2026-09-21**（很活跃）。
- ✅ **[实测]** 我实际安装并调用（装到 `research\_probe\libs`，未污染项目环境）：

```python
import baostock as bs
lg = bs.login()                      # → error_code=0, msg=success
bs.query_hs300_stocks(date="2017-01-03")   # → 300 行, first=['2017-01-02','sh.600000',...]
bs.query_hs300_stocks(date="2020-09-25")   # → 300 行, first=['2020-09-21','sh.600000',...]
bs.query_hs300_stocks(date="2026-09-29")   # → 300 行, first=['2026-09-28','sh.600000',...]
bs.query_zz500_stocks(date="2017-01-03")   # → 500 行
bs.query_zz500_stocks(date="2020-09-25")   # → 500 行
bs.query_zz500_stocks(date="2026-09-29")   # → 500 行
```

**实测结果：三个日期、两个指数，成员数全部精确等于 300 / 500。**

- 优点：免费、**无需 token**、`date` 参数即为时点查询、与项目回测窗口（2017-01 → 2026-09）完全匹配。
- 语义注意：返回的第一列是**最近一次调仓生效日**，不是查询日。例：查 `2020-09-25` 返回 `2020-09-21`。这是正确的 PIT 语义（该时点生效的成分清单），但别误当成"每日成分"。
- 局限：只有 HS300 与 ZZ500；不含成分权重；返回 GBK 中文名（需注意编码）。

### 4.2 来源 B：unliftedq/index-constitution

- 仓库：https://github.com/unliftedq/index-constitution ｜ PyPI：`index-constitution`
- ✅ **[实测]** 直接抓 CSV 并用 pandas 校验：

```
history/csi300.csv : 1225 行, 列 = symbol,name,opt-in,opt-out
    最早 opt-in = 2005-04-08（沪深300 基日）, 949 个不同 symbol
history/csi500.csv : 1097 行, 最早 opt-in = 2007-01-15, 1000 个不同 symbol
```

✅ **[实测]** 我用 `opt-in <= t < opt-out` 重建 PIT 池，成员数：

| 时点 | csi300 | csi500 |
|---|---|---|
| 2017-01-03 | **300** ✅ | **500** ✅ |
| 2020-09-25 | **300** ✅ | **500** ✅ |
| 2023-06-30 | **300** ✅ | — |
| 2026-09-29 | **300** ✅ | **500** ✅ |

样本（csi500 尾部）：`SZ301606,绿联科技,2026-06-12,` —— 含 2026 年的调仓，说明仍在维护。

> ### ⚠️ 重要更正（2026-09-30，来自 task-8 的交叉验证）
>
> **上面"成员数恰好 300/500 ✅"的结论对 CSI500 是误导性的：成员数对，但成员身份错。**
> 我在 `BENCHMARK_AUDIT.md` §5.2 中把该源与 baostock 做了逐名比对（Jaccard）：
>
> | 时点 | `index-constitution` vs baostock | 数据集 `csi500.txt` vs baostock |
> |---|---|---|
> | 2017-01-03 | **0.2837**（279/500 不一致）❌ | **1.0000** ✅ |
> | 2018-06-29 | 0.4184 ❌ | — |
> | 2019-06-28 | 0.5674 ❌ | — |
> | 2020-06-30 | 0.8149 ❌ | — |
> | 2022-06-30 | 0.9960 ✅ | 1.0000 ✅ |
>
> **根因**：`csi500.csv` 的 `opt-in` 日期分布显示，500 条集中在 2007-01（基日），之后**直到 2021-06 才再次出现 ≥20 条的大批量调仓**（2021-06 起每半年 50 条，正常）。即 **2007-02 → 2021-05 期间该文件几乎没有记录任何 CSI500 调仓**，等于把 2007 年的成分冻结了 14 年。
>
> **修正后的使用建议**：
> - **CSI500：`index-constitution` 只应从 2021-06 之后使用；2021-06 之前请改用 baostock。**
> - **CSI300：不受影响**（该文件有 24 个完整的大批量调仓月份，2005-04 → 2022-06），可继续使用。
> - **本项目股票池的权威来源应是数据集自带的 `instruments/csi300.txt` / `csi500.txt`** —— 实测与 baostock 在 8 个抽样时点中 6–7 个 Jaccard = 1.0。

- 优点：**区间形式**（opt-in/opt-out）比逐日快照更好用，直接生成任意时点的池；可 CSV / pip 包两种取用方式；**CSI300 覆盖 2005→2026 完整**。
- 📚 数据来源为**中证指数官方公告**（CSIndex announcements）+ 月度 GitHub Action 更新，见其 README。
- 局限：不提供权重；单一维护者；**CSI500 历史在 2021-06 前不可用**（见上方更正）；仍需与 baostock 交叉验证。

### 4.2.1 ⚠️ 已知未决项：2021-06-30 的成分归属（优先级最低，未闭环）

**这是本项目 PIT 股票池唯一一个免费源无法裁决的点，保留记录备查。**

✅ **[实测]** 数据集自带的 `csi300.txt` / `csi500.txt` 在 **2021-06-30** 这一天的成分，与 baostock 的同日快照不一致：

| 指数 | 不一致名数 | Jaccard | 但从下个时点起 |
|---|---|---|---|
| CSI300 | 25 / 300（8.3%） | 0.8462 | 2021-09-30 起 Jaccard = **1.0000** |
| CSI500 | 50 / 500（10%） | 0.8182 | 2021-09-30 起 Jaccard = **0.9940** |

相位测试（数据集 @2021-06-30 对比 baostock 在多个日期的快照）：

```
vs baostock @2021-06-15 : 0.8462 / 0.8182
vs baostock @2021-06-30 : 0.8462 / 0.8182
vs baostock @2021-07-15 : 0.8462 / 0.8182
vs baostock @2021-09-30 : 1.0000 / 0.9940   ← 从这里开始一致
```

**两种互斥解释（免费源无法区分）**：

1. 数据集正确、**baostock 在 2021-06 至 2021-09 之间滞后**。支持证据：📚 中证指数半年调仓通常于 6 月/12 月**第二个星期五收市后生效**，2021 年 6 月对应 **2021-06-11**，早于 2021-06-30。
2. 数据集**提前应用了 2021 年 9 月的调仓**，构成约 **60 个交易日的前视偏差**。

**影响上界**：约 **60 个交易日**（2021-06-30 → 2021-09），占 2005–2026 样本（5281 日）的 **1.1%**，且只在单一时间窗内。

**闭环方式（未做）**：查阅中证指数公司发布的 **2021 年 6 月样本股调整公告**（官方 PDF），确认生效日与名单。优先级最低。

**当前处置**：回测跨越 2021-06-30 → 2021-09 区间时**人工核查该窗口**，或对该窗口做敏感性测试（用/不用该成分版本各跑一次）。详见 `research/BENCHMARK_AUDIT.md` §5.3。

### 4.3 来源 C：yfiua/index-constituents — ❌ 不满足需求

✅ **[实测]** README 明示起始：

| 指数 | Start |
|---|---|
| csi300 | **2023/07** |
| csi500 | **2024/02** |
| csi1000 | 2025/04 |

→ 历史太短（2023 起），**无法覆盖 2017–2020 的回测窗口，不可用**。

### 4.4 来源 D：中证指数官网（csindex.com.cn）— ❌ 实测被挡

✅ **[实测]** 三个候选入口全部失败：

| 请求 | 结果 |
|---|---|
| `www.csindex.com.cn/csindex-home/indexInfo/index-basic-info?indexCode=000300` | **404** |
| `csi-web-dev.oss-cn-shanghai-finance-1-pub.aliyuncs.com/.../autofile/cons/000300cons.xls` | **403 Forbidden** |
| `.../autofile/closeweight/000300closeweight.xls` | **403 Forbidden** |
| `www.csindex.com.cn/csindex-home/indexInfo/index-history-cons?indexCode=000300&date=2020-06-30` | **404** |

→ 网上流传的 OSS 直链与 history API 目前**均不可用**（403/404）。**不要在这上面花时间**，改用 4.1 / 4.2。

### 4.5 来源 E：tushare `index_weight` — 免费额度不够

📚 tushare `index_weight`（指数成分和权重）文档：https://tushare.pro/document/1?doc_id=108 ；第三方接口说明：https://developer.aliyun.com/article/1751016
📚 该接口需要 **2000 积分**，免费账户通常不足。

→ 免费额度下不可用于历史成分/权重。**用 baostock + index-constitution 替代。**

---

## 5. 其他 Python 数据源（PyPI 实测时效）

✅ **[实测]** `GET https://pypi.org/pypi/<pkg>/json`：

| 包 | 最新版 | 最后上传 | 备注 |
|---|---|---|---|
| **akshare** | 1.18.97 | **2026-09-20** | 最活跃；聚合东财/新浪/中证等上百接口；`requires_python >=3.11`；依赖较重 |
| **baostock** | 0.9.4 | **2026-09-21** | 免费无 token；PIT 成分股的最佳免费源（见 §4.1） |
| tushare | 1.4.29 | 2026-03-25 | 需积分，免费额度受限 |
| efinance | 0.5.9 | 2026-07-17 | 东财封装，轻量 |
| adata | 2.9.5 | 2025-12-26 | 更新放缓 |
| pyqlib | 0.9.7 | 2025-08-15 | **PyPI 上是 0.9.7，项目用的是 0.9.8**（0.9.8 可能来自源码/git） |
| yfinance | 1.7.0 | 2026-08-26 | 见 §6 |

⚠️ 我**只验证了包在 PyPI 上的存在与时效**，没有逐个跑通 akshare / efinance / adata 的具体函数。akshare 的函数随上游改版频繁失效，选型前应对**具体函数**做一次冒烟测试。

---

## 6. 交叉校验源

### 6.1 Yahoo Finance chart API — 可用 ✅

✅ **[实测]**

```
GET https://query2.finance.yahoo.com/v8/finance/chart/600519.SS?range=5d&interval=1d
→ HTTP 200
meta: {"currency":"CNY","symbol":"600519.SS","exchangeName":"SHH","instrumentType":"EQUITY",
       "regularMarketPrice":1241.0,"longName":"Kweichow Moutai Co., Ltd.","timezone":"Asia/Shanghai"}
```

- 可用、无需 token，适合做**独立第三方的收盘价交叉校验**（尤其校验东财的复权与停牌口径）。
- ⚠️ 但注意：**官方 qlib dump 的 A 股数据本身就来自 Yahoo**，且 qlib 自己声明 Yahoo 质量 "might not be perfect"。所以 Yahoo **不能**当作权威裁决源，只能当"第二个意见"。

### 6.2 Stooq — ❌ 已被反爬盾挡住

✅ **[实测]** `GET https://stooq.com/q/d/l/?s=600519.cn&i=d` 返回的不是 CSV，而是 HTML + JS 挑战：

```html
<noscript>This site requires JavaScript to verify your browser.</noscript>
<script nonce="...">(async()=>{const c="AAAAAGq8hI8yN1Eq...",
  ... crypto.subtle.digest("SHA-256", ...) ... fetch("/__verify",{method:"POST",...}) ...})()
```

→ **SHA-256 proof-of-work 挑战**，需浏览器 JS 环境才能通过。**不可程序化使用，直接从候选名单里划掉。**

---

## 7. Hugging Face / Kaggle

### 7.1 Hugging Face（HF API 实测）

✅ **[实测]** `GET https://huggingface.co/api/datasets?search=<q>`：

| dataset | downloads | lastModified | 说明 |
|---|---|---|---|
| `QuantaAlpha/qlib_csi300` | 1205 | 2026-02-09 | qlib 格式 CSI300，最相关的现成品 |
| `joshuaxql/qlib_data` | 115 | **2026-09-23** | qlib 数据，更新最勤 |
| `glpltm/qlib_csi300` | 36 | 2026-02-23 | qlib CSI300 副本 |
| `neigezhu/china-a-share-1min-ohlcv` | **81,616** | 2026-08-21 | A 股 **1 分钟** OHLCV，若将来要上 intraday 可用 |
| `venvoo/china-a-share-l2-level2-limit-order-book-tick-data` | **41,160** | 2026-09-26 | L2 逐笔/订单簿，另类高频数据 |
| `ellendan/a-share-prices` | 3261 | 2026-03-03 | A 股价格 |
| `PuLam/seed_benchmark_2022_2026_qlib` | 10 | 2026-04-24 | qlib 格式，2022–2026 |

**判断**：`QuantaAlpha/qlib_csi300` 与 `joshuaxql/qlib_data` 值得作为**额外交叉校验源**，但都不如 `chenditc/investment_data` 有明确的多源校验流程与 manifest 校验机制。**不要**把 HF 数据集当主源（来源与口径不可追溯）。
📚 HF API 的 `downloads` 是最近 30 天滚动下载量，只反映热度，不代表质量。

### 7.2 Kaggle — 未验证

⚠️ 我**没有**验证 Kaggle 数据集：其数据集枚举与下载需要账号/API token，且 Kaggle 上的 A 股数据集普遍是**一次性快照、无更新、来源不明**。在本项目已有 1990–2026 逐日更新源的前提下，**边际价值接近 0，建议跳过**。

---

## 8. 选型建议（一句话版）

1. **主数据**：`chenditc/investment_data`（1990-12-19 → 2026-09-29，qlib 原生格式，免费，有 sha256 校验）。
2. **股票池**：不要用 `instruments=all`（含 ST / 次新 / 退市混合）；用 **baostock + index-constitution 交叉验证**后的 PIT CSI300 / CSI500 池。
3. **自建东财管线**：保留，但定位为**独立第二源与字段补充**（东财有行业、市值、换手率等 `adjclose` 之外的字段），不要在它上面重复承担全量历史成本。
4. **交叉校验**：东财 vs chenditc vs Yahoo，三方对同一票同一日收盘/复权价做 tolerance 检查。
5. **明确放弃**：Stooq（反爬）、中证官网直抓（403/404）、tushare 免费额度下的 `index_weight`、yfiua csi300（2023 起太短）、Kaggle（无更新）。
