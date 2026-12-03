# 第六轮｜补查本地实验登记

## 结论

补查范围内没有新增可核实的合格登记。要求为仅使用 2024–2025 年数据选定规则、20 万元无杠杆、每笔佣金 5 元及单边滑点 5 bp，主账户覆盖 2026-01-05 至 2026-11-30，并能从记录确认唯一主规则和起点与已查看的相关 2026 绩效隔离。若记录可以证明收集和锁定顺序，本轮接受本地证据。目录日期仅用于定位。

## 补查范围和证据

| 范围 | 可核查判断 |
| --- | --- |
| `experiments/alpha_lab` | CSI800 有明示预登记与代码约束，固定四种配置、每种三个种子，评估折止于 2023 年。CSI300 留出脚本固定单一配置，声明采用 2024 年前的选择，留出窗为 2024-01-01 至 2026-09-29。两组均不满足训练选择和主窗口口径。CSI300 留出配置未设置本金，执行默认 1 亿元，费用为比例费加最低 5 元。[CSI800 预登记](../../../alpha_lab/PREREGISTRATION_csi800.md#L17) · [CSI300 入口](../../../alpha_lab/_scripts/run_holdout_oos.py#L31) · [执行默认值](../../../../quantlab/alpha/core_runner.py#L414) |
| `experiments/csi300_alpha158_lightgbm`、`experiments/audit` | 盘点工作流、MLflow 文件目录、审计方案和工具。工作流继承 Qlib 基准，训练为 2008–2014 年，主回测为 2017–2020 年，本金 1 亿元。审计方案含预定准入项，未见目标账户的独立登记。MLflow 文件和结果库仅查文件类型与用途。[工作流](../../../csi300_alpha158_lightgbm/workflow.yaml#L1) · [基准配置](../../../../qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml#L20) · [审计门禁](../../../audit/AUDIT_PLAN.md#L151) |
| 20261009/10 的补充登记 | 递归盘点各实验的注册、协议和预运行清单。跨资产相位登记将已查看行情上的 20 个相位列为稳健性检验，仍为 10 万元且止于 10 月 9 日。错峰的成本登记属事后机制检验。价值现金流的相位、对照和集中度登记属于同一短窗的后续诊断。现金流主入口先写本轮 2025 选择，再算本轮 2026，但入口已载入先前质量结果用于对照，该顺序只能证明本轮选择写入在本轮 2026 重放之前。另核对趋势相位登记、新闻原始模型原型和损失归因递归目录。新闻登记确有封存哈希，但只封存执行核算原型，登记时市场账户为零。损失归因目录只见归因输出。 [跨资产相位](../../../multiasset_etf_20261010/phase_registration.json) · [错峰成本](../../../etf_staggered_20261010/cost_ablation_registration.json) · [价值对照](../../../value_cashflow_20261010/control_registration.json) · [现金流入口](../../../value_cashflow_20261010/run.py#L18) · [趋势相位](../../../trend_overlay_20261010/phase_registration.json) · [新闻原型](../../../news_pilot_20261010/raw_stock_model_registration.json) |
| `research_restart`、`research`、`quantlab`、`tools`、`output` | 核对重启子实验注册及模型清单。排名、ML、多任务、信号扫描为历史探索，相关登记使用 10 万元，模型哈希可标识各折权重，未绑定本轮主策略和验证起点。研究路线图、通用研究核心及数据工具中未找到关联目标主账户的登记。输出目录中的纸面账户初始快照为 10 万元，SQLite 账本只盘点文件名。其余目录为报告、手册或依赖包，未见单独的策略锁或模型快照登记。[重启模型登记](../../../research_restart/ranking_research_01/registration.json#L117) · [模型清单](../../../research_restart/ranking_research_01/model_manifest.json) · [路线图](../../../../research/ROADMAP.md#L55) · [账户初始快照](../../../../output/paper/initial_snapshot.json#L42) |
| `量化项目源码交接包_20260928.zip` | 列出压缩包全部条目，核对包内 `research/protocol_v4_validation.json` 与 `research/protocol_v5_price_inquiry.json`。v4 封存离线验证工程，不允许新增策略评分，明确把 2024–2025 列为留出期。v5 仅允许调查 510300 的五个 2020 年争议价格日。包内冻结执行代码、测试和文件清单未提供本轮主账户登记。[交接压缩包](../../../../量化项目源码交接包_20260928.zip) |

核查限于目录、登记、配置、代码和冻结元数据。没有打开验证收益文件、运行回测或用收益筛选登记。与第五轮相同，无法据此确认工作区外有无独立记录。已登记的策略和工程原型可以有自身的先后顺序，现存材料缺少把符合本轮口径的唯一规则及起点同相关 2026 验证暴露分隔开的记录。
