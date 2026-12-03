# 股票训练账本接口

本目录是基于 `quantlab/core/raw_stock_backtest.py` 的原始价格、现金持仓模拟，以及独立重建账本。它不读取文件、不访问网络、不连接券商。当前结果级别固定标记 `training_simulation_cash_dividends_only`；缺少完整的逐日 ST、停牌、涨跌停、公司行为和券商对账资料时，不得称为完整实盘或最终验收账本。

```python
from experiments.stock_50pct_20261201.execution_audit.stock_book import StockConfig, run_stock_book
from experiments.stock_50pct_20261201.execution_audit.stock_audit import audit_stock_book

config = StockConfig(initial_cash=200_000, lag=1)
book = run_stock_book(open_px, close_px, volume_shares, targets, limit_rates, events, config)
check = audit_stock_book(book, open_px, close_px, volume_shares, targets, limit_rates, events, config)
```

各 DataFrame 必须具有完全一致的交易日索引与股票列。价格为不复权人民币价格，成交量单位为股；支持沪市 60、688 和深市 00、30 的股票代码，支持 `SH600000` 或 `600000.SH` 格式。目标行全为有限值时作为该日收盘后的计划，整行 NaN 表示无新计划，非负目标之和不得超过 `gross_limit`。`lag=1` 对应次一交易日开盘，`lag=2` 对应隔日开盘。无开盘价、未知价格限制或涨停买入、跌停卖出不成交；目标为零的受阻卖出会在后续交易日继续尝试。容量按前一交易日成交股数的 `participation` 限制，缺成交量视为无容量，因此停牌后的首个复牌日可能保守地无法成交。

`limit_rates` 须按代码、日期供应经核实的涨跌幅比例；NaN 表示未知并阻止交易，正无穷表示已经证实无涨跌幅限制。仅根据板块推断不能覆盖 ST、首次上市、复牌或其他特殊情况。涨跌停参考价为前收盘扣现金分红，按分四舍五入；未实现其他除权或交易所例外。单笔默认上限主板及创业板 100 万股、科创板限价申报 10 万股；普通股票买入 100 股整数倍，科创板买卖 200 股起、超过后逐股递增，余额不足时允许一次卖出。股票代码、挂牌状态和板块交易权限必须另行核实。

默认每笔固定佣金 5 元，单边滑点为成交额的 0.05%，卖出印花税为成交额的 0.05%，过户费双边各为成交额的 0.001%；按费用分项记录到 `trades`，不把印花税并入佣金最低额。此处假设经手费、监管费已包含在佣金中，不再重复计收；券商具体佣金方案和费用分项取整需另行核对，本模拟暂不对分项按分取整。上海证券交易所的[收费说明](https://one.sse.com.cn/onething/gptz/)列示佣金、印花税和过户费；[税务公告](https://fgk.chinatax.gov.cn/zcfgk/c102416/c5211343/content.html)自 2023-08-28 起减半征收证券交易印花税；[科创板交易说明](https://edu.sse.com.cn/tib/poster/c/10608218/files/9e648d342c9847c1a10be219c0850178.pdf)列示科创板申报数量。

`events` 使用 `quantlab.core.fund_dividends.CashDistribution`，且登记日必须在本折交易日内。股息权按登记日收盘持股确定，除息日起计应收并减去持仓出售时相应的股息税准备，付款日计入现金；个股股息税按交易批次 FIFO 和持有时间模拟，税款结算时点为模型约定，非券商对账。停牌跨除息时使用除息后的前价作暂估。拆股、送股、配股、重组、退市处置、股息缴税权变动及股权登记异常均不在本账本支持范围；遇到这些事件需要补充真实公司行为模型，不能靠忽略事件输出可信的完整账本。每日价格调整因子不等于可核实的现金入账或税额。

审计逐笔核对成交价、T+1、限制价格、容量、数量和分项费用，并独立按批次重建现金、持仓、分红应收、税款与 NAV。其正确性仍取决于调用方提供的行情、每日规则和公司行为数据；审计通过不证明数据完整或不存在前视。训练期间原有 `quantlab.core.io.Panel.load(..., end='2025-12-31')` 仍会在截窗之前完整读取二进制文件，不符合禁止读取未来行情的要求，训练调用方应使用严格限字节的读取方式。

仅使用合成 2025 交易日的快速检查：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& .venv-paper/Scripts/python.exe -B -m experiments.stock_50pct_20261201.execution_audit.check_stock_book
```

## 训练折连续份额组合诊断

`portfolio_train_diagnostic.py` 使用已物理截断的 2023–2025 provider 和 `outputs/oof.pkl`，在三个训练折分别从 20 万元现金启动。每 5 个交易日，五个相位分别按 10 只、每只 9.5% 目标调仓；已持股票不再合资格时优先在下一可交易开盘退出，受阻持仓继续占用名额，其余池内每次最多换 2 只。已有仓位重新调整到等权目标并逐笔计费。合资格但缺少模型分数的已有持仓保留，不会因预测缺行而被当成资格消失。开盘和收盘价都以 `volume > 0` 限制有效性；停牌持仓使用上次有效收盘估值。每次开盘同代码同侧最多一笔。

输出 `training_runs.csv`：`model, fold, phase, case, first_date, last_date, net_return, max_drawdown, final_nav, trades, total_fee, ending_holdings, mean_cash_fraction, blocked_missing, blocked_limit_proxy, forced_exits, forced_exit_blocked, pool_benchmark_return`。另有 `training_daily.csv`、`training_trades.csv`、`training_fold_medians.csv`、`training_model_ranking.csv` 和 `training_manifest.json`。后两种场景为每笔佣金 10 元加单边 0.10% 滑点，或基础成本延迟一个交易日；印花税和过户费不随压力情景改变。池基准为按前一交易日资格计算的理论等权收盘收益，不扣费，也不是可交易账户。

该诊断用复权价格和连续份额，没有股票整手、开盘容量、逐笔成交量或显式公司行为现金。价格限制仅以主板 10%、科创板/创业板 20% 的复权开盘价相对前收盘的价格差和 0.5 个百分点缓冲近似，无法确认 ST、IPO、除权价和其他特殊规则。成分区间为事后重建，历史公告可得时点尚未核实；缺少公开财务事件和券商实际费用核对。所有训练结果均为研究诊断，不能标称真实逐股净收益或正式验收。

预先锁定模型后的调用方可以提供独立准备的时间范围明确的框架。函数不自行读取后续行情；`predictions` 的 MultiIndex 名为 `datetime, instrument`，只需已锁定模型列和 `fold` 列，`eligible` 必须为完整资格矩阵：

```python
from experiments.stock_50pct_20261201.execution_audit.portfolio_train_diagnostic import run_single_fold

result, daily, trades = run_single_fold(
    predictions, open_adj, close_adj, volume, eligible,
    model="ridge", fold="A", phase=0, case="base"
)
```

训练命令：`.venv-paper/Scripts/python.exe -B -m experiments.stock_50pct_20261201.execution_audit.portfolio_train_diagnostic`。合成验证命令：`.venv-paper/Scripts/python.exe -B -m experiments.stock_50pct_20261201.execution_audit.check_portfolio_train_diagnostic`。

## 整数股动态组合

`strict_share_portfolio.py` 是独立入口，不修改上述冻结的训练诊断实现。它按照当时实际持仓执行资格失效退出、五日排名换仓与保留仓等权重平衡，分别输出逐日现金与 NAV、整数股持仓、逐笔费用、股息和税务流水及因子异常提示。输入的分红记录使用 `CashDistribution`，必须在相应折内包含股权登记日；没有实际持股的除权事项不会产生账户权利。

```python
from experiments.stock_50pct_20261201.execution_audit.stock_book import StockConfig
from experiments.stock_50pct_20261201.execution_audit.strict_share_portfolio import run_share_portfolio

account = run_share_portfolio(
    predictions, raw_open, raw_close, raw_volume, adjustment_factor, eligible,
    upper_limit, lower_limit, documented_cash_dividends,
    model="momentum", fold="TEST", phase=0,
    config=StockConfig(max_weight=.095, gross_limit=.95),
)
```

上下限须是交易所对应交易日的实际人民币价格；无法核实填 NaN 以阻止成交。开盘成交采用有正成交量、开盘价不触及对应限价和预设滑点的模拟假设，不代表实际委托排队的成交记录。这里用于排除填充行情的是**当日最终成交量**，它在开盘时尚未完整可知，不能当作实时开盘可成交证明。整数股动态分支还允许科创板 689 前缀存托凭证，按科创板申报数量模拟，存托凭证的股息税待遇需另核。新股的特殊限制、ST、停牌和各类公司行为仍须依据来源补齐。现阶段仅实现现金分红，送股、转增、配股、拆并股或合并不能用本账本当成已处理；持仓期间调整因子变化生成的 `unresolved_actions` 是宽泛数值提示，因供应商因子精度可能产生大量微小变化，不能把提示条数当作公司行为次数。

本地 09/29 的可复跑脚本 `run_legacy_share_holdout.py` 以锁定信号、已获得的全市场东方财富除权表和本地原始数据推导原价作暂行模拟。所有现金股息的付款日尚未核实，因此以 2099-12-31 作为显式未到账哨兵，股息留作应收、不提供买入资金；该设定会影响路径，不能当成实际到账。ST 和特别交易日缺口使用固定板块限价近似，历史成分的公告时点也未核实。每份输出都有 SHA 清单，`verify_legacy_share_holdout.py` 可重建每笔交易、现金、股数、持仓市值和 NAV；账内核对不等于核实行情或分红的来源。公司公告与其他外部数据应先以全市场、与策略无关的方式取得，再在本地与持仓匹配。

五起点、基础/高成本/延迟三情景以 `run_isolated_share_scenarios.py --provider <隔离数据目录> --predictions <冻结信号文件> --tag <输出前缀>` 运行。输入使用该 provider 的完整 CSI800 历史并集，不用全测试期排名剪枝；当前仍以板块限价近似、未知现金付款日延期和不处理非现金公司行为为条件，输出仅是暂行结果。它同时比较 2025 年起与 2023 年起的资格暖机差异，并逐笔核对两种暖机下主相位是否相同。旧 09/29 全池结果可由 `verify_legacy_share_scenarios.py` 逐情景重建并核验费用、整手、T+1 和输出哈希。
