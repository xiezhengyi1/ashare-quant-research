# Round 14 外部 GitHub 技能核验

以下两项是不同仓库的独立 `SKILL.md`，供本轮研究方法参考。GitHub API 核验了仓库星数、许可证及各文件最近修改提交。两个固定版本原文均返回 HTTP 200，且与核验时相应默认分支的原文一致。本轮只使用文本方法，未安装或执行外部技能代码。

## 1. ml4t-evaluate-factor

`ml4t/skills`，54 星，Apache-2.0。文件提交 `c415df023dad7cf1c0923c526ebf5ca75c6b5e7c`，2026-09-01 UTC。[仓库](https://github.com/ml4t/skills) · [固定技能原文](https://github.com/ml4t/skills/blob/c415df023dad7cf1c0923c526ebf5ca75c6b5e7c/validation/evaluate-factor/SKILL.md)

- **可用方法**。以当日可交易横截面计算因子与事先定义的未来收益标签之间的 Spearman Rank IC，并报告有效交易日、各日有效标的数和方向。分组收益、因子衰减和换手只作筛选诊断，配对账本的净收益与回撤仍用于评价交易规则。
- **本轮边界**。原文示例跳过横截面少于 10 个观测的日期，这只是示例门槛。横截面不足时报告有效覆盖及可估范围。分组仅在当日候选数量足够时使用，避免拼接不同日期排名。原文教学例用朴素 t 统计量，但其统计护栏明确要求对相关 IC 序列使用 HAC。有效交易日太少时，IC 和分组结果只能描述。衰减应使用按标的和决策时刻构造的累计前瞻收益，示例的简单位移可能只取得未来某一时点对应的收益。

## 2. conducting-backtest-validation

`CaseMark/skills`，57 星，Apache-2.0。文件提交 `e1ee338ec3c92c26fb16ff17a9b46630e5b0f026`，2026-04-20 UTC。[仓库](https://github.com/CaseMark/skills) · [固定技能原文](https://github.com/CaseMark/skills/blob/e1ee338ec3c92c26fb16ff17a9b46630e5b0f026/skills/capital/conducting-backtest-validation/SKILL.md)

- **可用方法**。按交易日期排序并整日切分。先在训练段拟合筛选条件和阈值，再将冻结条件交给后续验证段。训练标签如果穿越验证起点，排除相关训练样本。记录全部已尝试的变体，再用相同日期、规则和成本的交易账本对比候选与基线。
- **本轮边界**。原文的 30% 留出比例、多年滚动窗和短历史使用 CPCV 的建议依赖样本和标签条件。本轮小样本更适合冻结时间切分并逐段报有效交易日、配对净收益与回撤，切分数增加不会产生新的交易日。原文将样本外跑输基准的比例标为 PBO，Bailey 等人的 CSCV 定义跟踪的是样本内胜者的样本外相对排名是否落在中位数以下。跑输基准可单独列为描述指标。[PBO 原论文](https://escholarship.org/uc/item/4w1110bb)

## 3. backtesting-frameworks

`wshobson/agents`，GitHub REST 核验时 43,142 星，MIT。文件提交 `be57c0b2e3c05c528ca6132b87410b385718775f`，2026-05-22 UTC。固定版本原文返回 HTTP 200，与核验时默认分支的原文一致。[仓库](https://github.com/wshobson/agents) · [固定技能原文](https://github.com/wshobson/agents/blob/be57c0b2e3c05c528ca6132b87410b385718775f/plugins/quantitative-trading/skills/backtesting-frameworks/SKILL.md)

- **可用方法**。正文分出训练、验证选参与最终测试，给出向前滚动的时间安排，并用预登记控制选择偏差、用决策时点可得数据控制前视偏差、把交易成本纳入绩效。用于本轮时，可先冻结候选、筛选规则和切分，再沿时间顺序对照使用同一成本口径的配对账本。
- **本轮边界**。正文给的是通用回测结构，样本较短时多个滚动窗口可能重用相同交易日。报告实际覆盖的不同交易日数，可信度由样本覆盖与独立检验决定。A 股整手、T+1、现金与成交时点沿用本地账本规则。
