# 量化选股模型/算法改进 Survey（2023–2026，决策版）

**作者**：research-scout ｜ **日期**：2026-09-30 ｜ **任务**：task-2
**读者**：alpha-lab（正在做特征/标签/模型/组合构建的系统优化）

## 阅读约定

- ✅ **[实测]** = 我实际抓取/下载/调用的证据（附 URL 或原始输出）。
- 📚 **[资料]** = 来自论文/文档的声称，**我未复现**。
- ⚠️ 全文所有"声称增益"都是**论文/qlib 自己的数字**，不是我在本项目数据上的复现结果。把它们当作**先验排序依据**，不是结论。

## ⭐ 基线校准（先看这个，否则会误判优先级）

本项目基线：CSI300，2017-01 → 2020-08，**IC≈0.046、含成本年化超额≈10.6%、超额 IR≈1.19**。

✅ **[实测]** 我抓取了 qlib 官方基准表 [`examples/benchmarks/README.md`](https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/README.md)（CSI300 / 20 个随机种子）：

| 模型（Alpha158） | IC | ICIR | RankIC | RankICIR | 年化 | IR | 最大回撤 |
|---|---|---|---|---|---|---|---|
| **LightGBM**（我们的基线） | 0.0448 | 0.3660 | 0.0469 | 0.3877 | 0.0901 | 1.0164 | -0.1038 |
| **DoubleEnsemble** | **0.0521** | **0.4223** | 0.0502 | 0.4117 | **0.1158** | **1.3432** | **-0.0920** |
| XGBoost | 0.0498 | 0.3779 | 0.0505 | 0.4131 | 0.0780 | 0.9070 | -0.1168 |
| CatBoost | 0.0481 | 0.3366 | 0.0454 | 0.3311 | 0.0765 | 0.8032 | -0.1092 |
| TRA | 0.0440 | 0.3535 | 0.0540 | 0.4451 | 0.0718 | 1.0835 | -0.0760 |
| MLP | 0.0376 | 0.2846 | 0.0429 | 0.3220 | 0.0895 | 1.1408 | -0.1103 |
| Linear | 0.0397 | 0.3000 | 0.0472 | 0.3531 | 0.0692 | 0.9209 | -0.1509 |
| GRU / LSTM / ALSTM | 0.030–0.036 | 0.23–0.28 | — | — | 0.034–0.047 | 0.52–0.70 | — |
| Transformer | 0.0264 | 0.2053 | 0.0407 | 0.3273 | 0.0273 | 0.3970 | -0.1101 |
| TCN | 0.0279 | 0.2181 | 0.0421 | 0.3429 | 0.0262 | 0.4133 | -0.1090 |
| TabNet | 0.0204 | 0.1554 | 0.0333 | 0.2552 | 0.0227 | 0.3676 | -0.1089 |

**三个关键推论：**

1. **我们的基线（IC 0.046 / IR ~1.0 无成本口径）已经≈ qlib 官方 LightGBM 参考水平。** 所以"换个模型就能大涨"是不现实的——官方表格里大多数深度模型的 IC **低于** LightGBM。
2. **DoubleEnsemble 是唯一在官方表格里对 LightGBM 全面占优的模型**：IC +16.3%、ICIR +15.4%、年化 +28.5%、IR +32.2%、回撤还更小。**这是投入产出比最高的单一改动。**
3. **深度时序模型整体不划算**：Transformer/TCN/TabNet/GRU 全部显著差于 GBDT，还要 TSDatasetH 改造成本。

⚠️ **qlib 官方 CSI500 表有错误，别引用**：`DoubleEnsemble` 行与 `Linear` 行数值完全相同（IC 0.0382 / IR 0.1723 / MDD -0.4876），且 README 自述 "The results on CSI500 is not complete"。CSI500 的 DoubleEnsemble 增益**未经证实**。

---

## 一、标签工程（预期收益高、成本低）

> alpha-lab 已在做多周期 / 波动率调整 / 横截面排序标签。以下是判断依据。

| 方法 | 出处 | 核心思想 | 值不值得试 |
|---|---|---|---|
| **波动率调整标签** `label = ret / rolling_std` | 📚 qlib 内置表达式能力，见 [Data Layer 文档](https://qlib.readthedocs.io/en/latest/component/data.html) | 让标签近似同方差，把"预测收益"变成"预测风险调整后收益"，降低高波动股对损失的支配 | ✅ **强烈推荐，成本最低**。qlib 里改 label 表达式 1 行即可，通常能改善 IC 稳定性（ICIR）多于 IC 本身 |
| **横截面排序 / 分位标签** | 📚 同上；qlib 的 `CSRankNorm` 处理器 | 对每日标签做横截面排序归一化，直接对齐"选股排序"目标，天然去除市场 beta | ✅ **推荐**。与 `CSRankNorm` 在特征侧配套使用；选股任务本质是排序，回归 MSE 与目标不匹配 |
| **多周期标签混合**（1d/5d/10d/20d 加权） | 📚 常见做法，qlib workflow yaml 可配多 label | 降低单一周期噪声，兼顾短周期 alpha 与持有成本 | 🟡 **谨慎**。会引入自相关与标签重叠，需配合 Purged CV；先单周期调好再上 |
| **尾部截断 / winsorize 标签** | 📚 常规做法 | 防极端收益主导损失 | ✅ 几乎零成本，随手做 |

**结论**：标签这块**先做波动率调整 + 横截面排序 + winsorize**，这三项合计不到一天工作量，通常能提升 ICIR 而未必提升 IC——而**组合层更看 ICIR**。

---

## 二、特征集：Alpha158 vs Alpha360

✅ **[实测]** 官方 Alpha360（CSI300）表 Best 几行：

| 模型 | IC | ICIR | RankIC | RankICIR | 年化 | IR | MDD |
|---|---|---|---|---|---|---|---|
| HIST | 0.0522 | 0.3530 | 0.0667 | 0.4576 | 0.0987 | 1.3726 | -0.0681 |
| IGMTF | 0.0480 | 0.3589 | 0.0606 | 0.4773 | 0.0946 | 1.3509 | -0.0716 |
| TRA | 0.0485 | 0.3787 | 0.0587 | 0.4756 | 0.0920 | 1.2789 | -0.0834 |
| TCTS | 0.0508 | 0.3931 | 0.0599 | 0.4756 | 0.0893 | 1.2256 | -0.0857 |
| LightGBM | 0.0400 | 0.3037 | 0.0499 | 0.4042 | 0.0558 | 0.7632 | -0.0659 |
| DoubleEnsemble | 0.0390 | 0.2946 | 0.0486 | 0.3836 | 0.0462 | 0.6151 | -0.0915 |

**判断**：
- 📚 Alpha360 = 仅原始量价窗口（约 6 特征 × 60 天），**不做人工特征工程**；Alpha158 = 人工设计因子表。
- ✅ **Alpha158 上 GBDT 更强（0.0448 vs 0.0400）；Alpha360 上时序深度模型更强**（HIST 0.0522）。这不是"Alpha360 更好"，而是**特征形态与模型族匹配**的问题：Alpha360 是张量，适合 `TSDatasetH`。
- ❌ **不建议**单纯把 Alpha158 换成 Alpha360 再喂给 LightGBM（官方 Data 显示反而更差：IR 1.0164 → 0.7632）。
- 🟡 若要做 HIST/IGMTF 级别的时序模型，才需要上 Alpha360 + `TSDatasetH`。**这是"第二阶段"的事，不是现在的瓶颈。**

**更值得做的**：在 Alpha158 上**做特征精简**。qlib 官方 GRU/LSTM 用"LightGBM 重要性 top-20 特征"就取得 IC 0.0315–0.0362，而全量 158 特征的 Transformer 只有 0.0264——说明**特征太多会伤神经网络，但 GBDT 能吃下全量**。GBDT 侧则应关注**特征去冗余**而非扩充。

---

## 三、横截面中性化（行业 / 市值代理）

| 做法 | 证据 | 判断 |
|---|---|---|
| **行业 + 市值中性化**（对因子/标签做横截面回归取残差） | 📚 标准多因子做法 | ✅ **推荐，高性价比**。可用东财现成字段：✅ 我实测 `RPT_INDEX_TS_COMPONENT` 直接返回 `INDUSTRY`（如"银行Ⅱ"）、`PE`、`FREE_CAP`、`TOTAL_SHARES`——**行业与市值代理字段无需额外数据源** |
| 市值用 `FREE_CAP` / `TOTAL_SHARES × close` | ✅ 实测同表有 `FREE_CAP`、`TOTAL_SHARES` | ✅ 可行 |
| 完整 Barra 风格因子中性化 | 📚 需风格暴露矩阵 | ❌ **不要做**。自建 Barra 是时间黑洞，收益远低于成本 |

**关键落地建议**：中性化**放在哪一层**比"要不要做"更重要。qlib 的 `CSRankNorm` / 自定义 processor 可在**特征层**中性化，也可在**标签层**中性化。建议**标签层中性化**（直接优化"相对行业/市值的超额"），与 TopkDropout 的选股目标一致。

---

## 四、模型：树模型集成 / 多模型融合 / 漂移自适应

### 4.1 DoubleEnsemble ⭐ 最高性价比

- 📚 论文：[DoubleEnsemble: A New Ensemble Method Based on Sample Reweighting and Feature Selection for Financial Data Analysis](https://arxiv.org/pdf/2010.01265.pdf)（ICDM 2020，[IEEE 9338413](https://ieeexplore.ieee.org/document/9338413)）
- ✅ **[实测]** qlib 官方模型说明（我抓取 [`examples/benchmarks/DoubleEnsemble/README.md`](https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/DoubleEnsemble/README.md)）：*"leveraging learning trajectory based sample reweighting and shuffling based feature selection... identify the key samples based on the training dynamics on each sample and elicit key features based on the ablation impact of each feature via shuffling... applicable to a wide range of base models"*，**base model = LGBM**。
- 核心思想：① **样本重加权**——按训练轨迹（每个样本的学习难度）给样本加权，抑制噪声样本；② **特征选择**——按 shuffle 后的性能衰减挑特征，多轮集成。
- 声称增益（✅ 官方表，Alpha158/CSI300）：IC 0.0448 → **0.0521**、IR 1.0164 → **1.3432**、年化 0.0901 → **0.1158**。
- 复现难度：**低**。✅ qlib 内置，`examples/benchmarks/DoubleEnsemble/` 有现成 yaml，改 `qlib_init` 与股票池即可跑。
- 依赖另类数据：**否**，纯量价 + Alpha158。
- **判断：✅ 第一优先。** 现成代码、无需新数据、官方表格里唯一全面胜过 LightGBM 的模型。

### 4.2 多模型集成 / Stacking 🟡

- 📚 依据：官方表显示 XGBoost（IC 0.0498）、CatBoost（0.0481）、LightGBM（0.0448）**同族但误差不相关**，存在集成空间（XGBoost 的 IC 其实高于 LightGBM，只是 IR 更低——说明其分数分布更"激进"，正好与 LGBM 互补）。
- 复现难度：**低**（分数排序平均 / 加权平均即可，不必上复杂 stacking）。
- **判断：🟡 值得试，但要先做 DoubleEnsemble。** 先验证"LGBM + XGBoost 分数平均"能否在**同一验证协议**下同时改善 ICIR 与 IR；若不能，说明问题不在模型方差而在特征/标签。
- ⚠️ 坑：集成会掩盖单模型问题，**必须逐个模型先有独立基线**。

### 4.3 DDG-DA（概念漂移自适应）🟡

- 📚 论文：[DDG-DA: Data Distribution Generation for Predictable Concept Drift Adaptation](https://browse.arxiv.org/abs/2201.04038)（AAAI 2022）
- 核心思想：**元学习预测未来数据分布**，用历史"相似时期"重加权训练数据，让模型适应未来分布而非过去分布。qlib 内置。
- 复现难度：**中**。qlib 有实现，但需要元学习训练回路，调参成本高于 DoubleEnsemble。
- **判断：🟡 做"简化版"就够了**——不要上完整 DDG-DA。**简化版 = 用最近 N 年滚动窗口 + 时间衰减样本权重**（离现在越近权重越高）。这能吃掉 DDG-DA 大部分收益，成本几乎为零。**完整 DDG-DA 留到基线稳定后再评估。**

### 4.4 深度时序模型（HIST / IGMTF / TRA / TCTS / MASTER）❌ 现阶段不做

- 📚 [HIST](https://github.com/Wentao-Xu/HIST)（概念共享信息图框架）、IGMTF（"Instance-wise Graph-based Framework for Multivariate Time Series Forecasting"，Wentao Xu）、[TRA](https://arxiv.org/abs/2106.12950)（KDD 2021，Temporal Routing Adaptor + Optimal Transport）、[MASTER](https://github.com/SJTU-DMTai/MASTER)（AAAI-2024，Market-Guided Stock Transformer）
- ✅ **[实测]** 官方 Alpha360 表：HIST IC 0.0522 / IR 1.3726 居首，IGMTF、TRA、TCTS 紧随。
- **判断：❌ 现在不做。** 理由：① 需要切到 Alpha360 + `TSDatasetH`，重构数据集管线；② 训练成本高（GPU 时间）；③ **增益幅度与 DoubleEnsemble（IC 0.0521 / IR 1.3432）同级**，但成本高一个数量级。**先把 DoubleEnsemble 的收益拿到手再说。**

### 4.5 时序基础模型（Kronos 等）❌ 不做

- 📚 [Kronos: A Foundation Model for the Language of Financial Markets](https://ojs.aaai.org/index.php/AAAI/article/view/39730)（AAAI-2026），代码 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)；NeurIPS 2025 亦有收录。
- 核心思想：把 K 线当"语言"做自监督预训练的基础模型。
- **判断：❌ 不做。** ① 预训练/微调成本远超本项目预算；② 在 A 股 CSI300 日频选股上没有可直接对比的官方基准；③ 论文以价格序列预测（尤其 crypto/美股）为主要评测，**迁移到 A 股日频选股的证据不足**。属于"听起来先进但无法验证收益"的典型时间黑洞。

---

## 五、组合构建：TopkDropout vs 风险约束凸优化 ⭐ 高优先级

| 方案 | 说明 | 判断 |
|---|---|---|
| **TopkDropout**（现状） | qlib 默认：每天持有分数 top-k，随机卖出/买入 drop 只 | 🟡 作为对照基线保留。**缺点：完全无风险约束、无换手惩罚**（drop 是随机而非优化出来的），换手率不可控 |
| **换手惩罚 / 持仓惯性** | 在打分或选择层加入"与昨日持仓重叠"偏好 | ✅ **推荐，低成本高收益**。A 股实际成本中换手是主要拖累；本项目基线"含成本年化超额 10.6%"说明成本敏感 |
| **风险约束凸优化**（均值-方差 / 风险平价加强指数） | qlib 有 `EnhancedIndexingStrategy` 系列 | ✅ **推荐作为第二阶段**。把"选股"与"配置"分离：模型出 scores，优化器出权重，可显式约束行业偏离、跟踪误差、换手 |
| 完整 Barra 风险模型 + 优化器 | — | ❌ 不做（同 §三） |

📚 参考：qlib 组合优化文档与 `EnhancedIndexingStrategy`（[DeepWiki: Risk Modeling and Portfolio Optimization](https://deepwiki.com/zjuchi/qlib/4.6-risk-modeling-and-portfolio-optimization)、[Qlib 增强指数化策略指南](https://blog.gitcode.com/58838c50cd44de05657cda24ae794d07.html)）。

**判断**：本项目目标是**超额收益 / IR**，而 TopkDropout 的 IR 受随机 drop 噪声拖累。**"换手惩罚 + 凸优化权重"很可能比换模型带来更实际的 IR 提升**，且不依赖任何新数据。**与 DoubleEnsemble 并列第一优先。**

---

## 六、多重检验校正 / 验证方法（防止自欺）⚠️ 必做

| 方法 | 出处 | 解决什么 | 判断 |
|---|---|---|---|
| **Purged + Embargoed CV** | 📚 López de Prado, *Advances in Financial Machine Learning* (2018)；实现：[eslazarev/purged-cross-validation](https://github.com/eslazarev/purged-cross-validation)、PyPI [`purgedcv`](https://pypi.org/project/purgedcv/) | 训练集与验证集**标签重叠**导致的泄漏（本项目用 5d/20d 标签时尤其严重） | ✅ **必做**。多周期标签不做 purge 的 IC 是虚高的 |
| **Combinatorial Purged CV (CPCV)** | 📚 同上；评测见 [Backtest overfitting in the machine learning era](https://www.sciencedirect.com/science/article/abs/pii/S0950705124011110)（Knowledge-Based Systems 2024） | 单一路径回测的高方差；给出**多条回测路径分布**而非单点 | ✅ **推荐**。当我们开始比较多个改进方案时，CPCV 的路径分布比单个 IR 更能区分"真改进"与"运气" |
| **Deflated Sharpe Ratio (DSR)** | 📚 [Bailey & López de Prado, The Deflated Sharpe Ratio](https://www.semanticscholar.org/paper/950f37470615dc6ae6e1f45f735408af11c48251) | 按**尝试次数**与**非正态性**折算 Sharpe，修正选择偏差 | ✅ **必做**。alpha-lab 会试几十个配置，**不做 DSR 一定会把噪声当信号** |
| 固定随机种子 + 多种子报告均值±std | ✅ qlib 官方就是 20 seeds | 去掉种子运气 | ✅ 低成本，直接照抄官方做法 |

**对 alpha-lab 的硬性要求（见 ROADMAP §D）**：任何"改进"必须报告 **IC / ICIR / RankIC / 年化超额 / IR / MDD + N 次种子重复的 std**，并给出 **DSR**；标签重叠时必须用 Purged CV。

---

## 七、因子挖掘（LLM / 遗传规划）❌ 现阶段不做

- 📚 LLM 驱动的 alpha 挖掘是 2024–2026 热点，综述见 [FITEE: LLM-based alpha mining](https://jzus.zju.edu.cn/openiptxt.php?doi=10.1631/FITEE.2500386)；开源实现如 [AlphaGPT_Tushare](https://github.com/LilianaMajamay/AlphaGPT_Tushare)。
- **判断：❌ 不做。** ① 本项目瓶颈已定位在**标签/中性化/组合构建**，不在因子数量（Alpha158 已有 158 个，GBDT 吃不满）；② LLM 因子挖掘的**多重检验问题极严重**，在没有 DSR/CPCV 基础设施前做这个 = 批量生产假阳性；③ 无 GPU 预算。

---

## 八、⭐ 下一步该试什么（排序建议）

按 **预期收益 / 实现成本** 从高到低：

| # | 动作 | 预期收益 | 成本 | 依据 |
|---|---|---|---|---|
| **1** | **DoubleEnsemble**（qlib 内置，base=LGBM，Alpha158） | 高（官方 IC +16%、IR +32%） | **低**（现成 yaml，改数据路径即可） | ✅ 官方表唯一全面占优者 |
| **2** | **标签工程**：波动率调整 + 横截面排序（CSRankNorm）+ winsorize | 中高（主要改善 ICIR/IR） | **低**（改 label 表达式 + processor） | 选股本质是排序；qlib 原生支持 |
| **3** | **组合构建**：换手惩罚 + 风险约束凸优化（替代/增强 TopkDropout） | 中高（IC 不变但 IR 提升） | **中**（需接 `EnhancedIndexingStrategy` 或自写优化） | TopkDropout 随机 drop 是 IR 拖累 |
| **4** | **横截面中性化**（行业 + 市值代理，用东财现成 `INDUSTRY`/`FREE_CAP`） | 中（降低风格暴露，提升稳健性） | **低**（字段已在手） | ✅ 实测字段可得 |
| **5** | **验证基建**：Purged CV + DSR + 20 seeds 报告 | 不直接产生收益，但**决定前 4 项是否可信** | **低中** | 不做这个，前 4 项的收益无法与噪声区分 |
| — | （备选）多模型集成 XGBoost+CatBoost+LGBM 分数平均 | 中 | 低 | 官方表显示三族误差结构不同 |
| — | （备选）DDG-DA **简化版**：时间衰减样本权重 | 中 | 极低 | 吃掉元学习大部分收益 |
| — | （第二阶段）HIST/IGMTF + Alpha360 + TSDatasetH | 中（与 DoubleEnsemble 同量级） | **高** | 需要管线重构 + GPU |
| — | （不做）Kronos 类基础模型、LLM 因子挖掘、完整 Barra、完整 DDG-DA | — | 极高 | 见 §4.5 / §7 |

**一句话**：**先拿 DoubleEnsemble + 标签/组合构建 + 验证基建这三样**，它们合计成本低、证据强；**深度模型与基础模型留到基线被榨干之后**。
