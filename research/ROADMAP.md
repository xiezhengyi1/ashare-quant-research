# ROADMAP：一页决策清单

**作者**：research-scout ｜ **日期**：2026-09-30 ｜ **任务**：task-2
**依据**：`DATASETS.md`（实测数据源）、`MODEL_SURVEY.md`（模型 survey）。所有 URL 见那两份文档。

---

## (a) 数据决策

| 决策 | 内容 | 状态 |
|---|---|---|
| **主数据源** | ✅ **已采纳 `chenditc/investment_data` release `2026-09-29`**（540.6 MB，qlib bin 原生格式）。理由：免费、无需 token、覆盖 **1990-12-19 → 2026-09-29**（35 年）、带 `adjclose`、有多源交叉校验与 sha256 校验 | **已落地**（data-builder 验证：calendars 2000-01-04 → 2026-09-29，6163 只，含 PIT 指数成分文件）|
| **股票池（PIT）** | 用 **baostock**（`query_hs300_stocks` / `query_zz500_stocks`，按 `date` 时点查询，实测 2017/2020/2026 三时点均精确返回 300/500）+ **unliftedq/index-constitution**（`opt-in/opt-out` 区间，CSI300 自 2005-04-08、CSI500 自 2007-01-15，实测成员数精确 300/500）**交叉验证**后确定。两者不一致的时点需人工核查 | ⏳ 待落地 |
| **官方 qlib dump** | ❌ **不再作为主源**。实测：最新 release `v3`（2024-05-22）价格日历只到 **2022-12-30**，且 `instruments/csi300.txt` 恰好 300 条 end date = **2020-09-25**、max end date 就是它 → **CSI300 股票池在 2020-09-25 后为空**。这正是项目"截止 2020-09-25"的根源。且其数据采集自 Yahoo | 已排除 |
| **交叉校验源** | Yahoo chart API（✅ 实测可用）对东财 / investment_data 的同票同日收盘做 tolerance 检查。**注意** Yahoo 只是"第二个意见"，不是权威裁决源（官方 dump 也来自 Yahoo） | ⏳ 待落地 |
| **东财管线定位** | 保留，但改为**独立第二源 + 字段补充**（`INDUSTRY` / `PE` / `FREE_CAP` / `TOTAL_SHARES` 等），**不再承担全量历史成本**。✅ 实测 `RPT_INDEX_TS_COMPONENT` 可用（`TYPE="1"`→沪深300 带 WEIGHT，`TYPE="6"`→中证500，`MAXTRADEDATE=2026-09-29`） | 调整中 |
| **退市股 / 幸存者偏差** | ⚠️ investment_data 的价格表**包含退市股**（底稿含 1990 起 Wind 数据），但 `ts_a_stock_list` 的 `delist_date` 元数据 **2022-07 后陈旧**（5023 只中仅 189 只有 delist_date）。**正确做法：不要用 stock list 定义股票池，用"某日是否有 bar"作为可交易标志** | ⚠️ 必须遵守 |
| **明确放弃的数据源** | Stooq（✅ 实测已被 SHA-256 JS 反爬盾挡住）、中证指数官网直抓（✅ 实测 404/403）、tushare `index_weight`（需 2000 积分，免费额度不够）、yfiua/index-constituents（csi300 仅 2023/07 起，太短）、Kaggle（无更新、来源不明） | 已排除 |

---

## (b) 前 5 个最值得试的改进（按 预期收益 / 实现成本 排序）

| # | 改进 | 预期收益 | 成本 | 依据（见 MODEL_SURVEY） |
|---|---|---|---|---|
| **1** | **DoubleEnsemble**（qlib 内置，base=LGBM，Alpha158） | **高**：官方 IC 0.0448→**0.0521**(+16%)、年化 0.0901→**0.1158**(+28%)、IR 1.0164→**1.3432**(+32%)、回撤更小 | **低**：现成 yaml，改数据路径即可 | §4.1；官方表里唯一对 LGBM 全面占优者 |
| **2** | **标签工程**：波动率调整 + 横截面排序（`CSRankNorm`）+ winsorize | **中高**：主要改善 ICIR / IR（选股本质是排序，回归 MSE 与目标不匹配） | **低**：改 label 表达式 + processor | §一 |
| **3** | **组合构建**：换手惩罚 + 风险约束凸优化（替代/增强 TopkDropout） | **中高**：IC 不变但 IR 提升；A 股成本中换手是主要拖累 | **中**：接 `EnhancedIndexingStrategy` 或自写优化 | §五；TopkDropout 的 drop 是**随机**的，非优化结果 |
| **4** | **横截面中性化**（行业 + 市值代理） | **中**：降低风格暴露，提升稳健性 | **低**：字段已在手（东财 `INDUSTRY`/`FREE_CAP`，✅ 实测可得） | §三；建议在**标签层**中性化 |
| **5** | **验证基建**：Purged CV + DSR + 20 seeds 报告 | **不直接产生收益，但决定前 4 项是否可信** | **低中** | §六；不做则改进无法与噪声区分 |

**备选（做完 1–5 后）**：多模型集成（XGBoost IC 0.0498 高于 LGBM 但 IR 更低，误差结构互补）｜DDG-DA **简化版**（时间衰减样本权重，成本≈0）。

**第二阶段（基线被榨干后再考虑）**：HIST / IGMTF + Alpha360 + `TSDatasetH` —— 官方 Alpha360 表 HIST IC 0.0522 / IR 1.3726，**增益与 DoubleEnsemble 同级但成本高一个数量级**。

---

## (c) 明确的「不要做」清单

| 不要做 | 原因 |
|---|---|
| **Alpha158 → Alpha360 再喂 LightGBM** | ✅ 官方数据：IR 反而从 1.0164 **降到 0.7632**。Alpha360 是给时序深度模型用的张量特征，不是"更好的特征" |
| **HIST / IGMTF / TRA / TCTS / MASTER 等深度时序模型**（现阶段） | 收益与 DoubleEnsemble 同级，但需重构数据集管线到 `TSDatasetH` + GPU 训练，成本高一个数量级。**先拿便宜的收益** |
| **Kronos 类时序基础模型** | 预训练/微调成本远超预算；无 A 股 CSI300 日频选股的可比基准；迁移证据不足。典型"听起来先进但无法验证收益" |
| **LLM / 遗传规划因子挖掘** | 瓶颈在标签/中性化/组合构建，**不在因子数量**（Alpha158 已有 158 个，GBDT 吃不满）；且在 DSR/CPCV 基建就绪前做这个 = **批量生产假阳性** |
| **完整 Barra 风格风险模型** | 自建风格暴露矩阵是时间黑洞，收益远低于成本。用行业 + 市值代理中性化足够 |
| **完整 DDG-DA** | 元学习训练回路调参成本高；**简化版（时间衰减样本权重）能吃掉大部分收益**，成本≈0 |
| **官方 qlib dump 作为主数据源** | 价格只到 2022-12-30、CSI300 池冻结在 2020-09-25、底层是 Yahoo |
| **用东财 `clist`（当前快照）定义历史股票池** | ✅ 实测它只含今天仍在交易的股票，已退市股不出现 → **直接引入幸存者偏差** |
| **Stooq / 中证官网直抓 / tushare `index_weight` 免费额度** | ✅ 实测全部不可用（反爬 / 403 / 积分不足） |
| **只跑一次回测就下结论** | 见 (d) |

---

## (d) 对验证方法的要求（硬性）

任何"改进"在声称有效之前，**必须**满足：

1. **报告完整指标集**：`IC / ICIR / RankIC / RankICIR / 年化超额 / IR / MDD`，且**必须含成本**。
   - 只用 IC 说话不够——官方表里 XGBoost 的 IC（0.0498）**高于** LightGBM（0.0448），但 IR（0.9070）**低于**它（1.0164）。**IC 与 IR 会给出相反结论。**
2. **多种子重复**：照抄官方做法，**至少 20 个随机种子**，报告 **均值 ± std**，而不是单点。不同种子的 IR 标准差可达 ±0.3。
3. **Deflated Sharpe Ratio（DSR）**：alpha-lab 会试几十个配置，**不做多重检验校正必然把噪声当信号**。📚 [Bailey & López de Prado](https://www.semanticscholar.org/paper/950f37470615dc6ae6e1f45f735408af11c48251)。
4. **Purged + Embargoed CV**：**只要用了多周期 / 重叠标签就必须做**，否则训练集与验证集标签重叠 → IC 虚高。📚 实现：[eslazarev/purged-cross-validation](https://github.com/eslazarev/purged-cross-validation)、PyPI `purgedcv`。
5. **CPCV（Combinatorial Purged CV）**：当需要在多个改进方案间排序时，用**回测路径分布**而非单条曲线判断，避免"运气好的那条路径"。📚 [Knowledge-Based Systems 2024 评测](https://www.sciencedirect.com/science/article/abs/pii/S0950705124011110)。
6. **固定并公开数据切分**：`train / valid / test` 日期区间必须固定且对所有方案一致；**测试集只允许看一次**。
7. **禁止在同一测试集上反复调参**：调参用 valid，最终只在 test 上验证一次。
8. ⚠️ **不要引用 qlib 官方 CSI500 基准表**：其 `DoubleEnsemble` 行与 `Linear` 行数值完全相同，是复制错误；README 自述 CSI500 "not complete"。

---

## 一句话总结

**用 investment_data(2026-09-29) 做数据、baostock + index-constitution 交叉验证做 PIT 股票池；先上 DoubleEnsemble + 标签工程 + 组合构建优化 + 验证基建这四项低成本高证据的改动；深度模型和基础模型留到基线被榨干之后。**
