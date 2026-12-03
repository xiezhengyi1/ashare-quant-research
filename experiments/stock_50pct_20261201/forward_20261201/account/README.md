# 前瞻模拟账户

在仓库根目录运行。命令读写本地文件，资金均为虚拟资金。

```powershell
$module = 'experiments.stock_50pct_20261201.forward_20261201.account.ledger'
$forward = 'experiments/stock_50pct_20261201/forward_20261201'
.venv-paper/Scripts/python.exe -m $module init 2026-12-01 "$forward/PROTOCOL.md"
.venv-paper/Scripts/python.exe -m $module seal 2026-12-01 2026-12-02 "$forward/signals/2026-12-01"
.venv-paper/Scripts/python.exe -m $module settle 2026-12-02 "$forward/market/settlement_2026-12-02.json"
```

信号日 15:00 之后、下一交易日 09:15 之前封存。使用已核验的 `status.json`、`rankings.csv` 和 `eligible.csv`。排名之外的仓位按既有资格和轮换规则处理。清单中的 `no_candidates` 表示数据齐备且确无候选。`pending_data` 表示意图继续等待，过期的开盘不能补记。会话须按交易所日历继续，每次封存前先结算前一份意图。

`live/genesis.json` 保存各 20 万元的两账户和规则快照。`live/intents` 和 `live/settlements` 追加保存封存与落账的时刻、输入文件原字节及 SHA-256。后续使用同一版本的信号生成器和账本。以相同输入重复调用会返回已登记记录。结算保留独立现金、实际股数、待上市股份、税费、分红与受限执行计数。收盘后才可结算当日，未见行情之前没有成交。`--ledger <目录>` 可指定独立账本目录进行核验。

## 结算输入

每个交易日一份 UTF-8 JSON。由来源明确的当日原始成交行情、交易所或数据商给出的实际日价格限制、复权因子和公司公告整理。把原始档案路径或公告标识写入 `source`。`settlement_YYYY-MM-DD.json` 与信号生成使用的收盘资料独立。

示例为受控样本，价格只用于说明字段。

```json
{
  "session": "2026-12-02",
  "source": "受控样本：行情档案和公司行动档案标识",
  "quotes": [
    {"symbol":"SH600000","open":10,"close":10,"volume":100000,"factor":1,"upper_limit":11,"lower_limit":9}
  ],
  "cash_distributions": [],
  "share_distributions": []
}
```

- `open`、`close` 用不复权元价，`volume` 用股。停牌可记零量及空价格。缺报价或缺已知涨跌停价时当日相应股票不撮合。若经已核验证据确认无涨跌幅限制，分别填 `"inf"` 和 `"-inf"`。日期须为实际开市日。
- `factor` 使用与前日同一基准的复权因子。已持证券缺因子或因子出现超过 0.1% 的未解释跳变时，屏蔽该证券的开盘撮合，并在对应账户留档。公司行动按已证实的明细单独记录。
- 现金分红在股权登记日的资料中提供 `code, record_date, ex_date, payment_date, per_share`，金额为每股税前元。送转股在登记日资料中提供 `code, record_date, ex_date, bonus_ratio, it_ratio, listing_date`，比例为每十股送转股数。按已核实日程计提、付款或转为上市股份。确认当日没有相关事件才使用空列表。
- 拒绝在开盘后补封信号。同一份结算市场材料重跑幂等，已落账的不同材料会触发冲突。

运行 `.venv-paper/Scripts/python.exe -m unittest experiments.stock_50pct_20261201.forward_20261201.account.test_ledger` 可验证受控时钟、纯现金、整手费用、无报价拦截和重跑。

## 从收盘档案生成结算文件

日行情采用市场采集器的 `bars_YYYY-MM-DD.csv` 和 `manifest_YYYY-MM-DD.json`，转换时会检查日期、行数和行情文件哈希，并从已封存排名和上次结算持仓确定关注集合。首日取每个账户前十，此后在轮换日纳入可能进入排名候选池的股票，其他日期保留已有持仓。涨跌停价取同日行情档案字段；不以昨日收盘价推算。缺价、缺因子和其他字段缺项保存在 `quote_gaps`，缺必要执行字段的股票进入原账本的未成交逻辑。

```powershell
$adapter = 'experiments.stock_50pct_20261201.forward_20261201.account.market_adapter'
.venv-paper/Scripts/python.exe -m $adapter 2026-12-02 "$forward/market/actions_2026-12-02.json" "$forward/market/settlement_2026-12-02.json"
```

`actions_YYYY-MM-DD.json` 由核对过登记日公告或登记日筛选的公司行动报表后编制。字段为 `session`、`source`、`record_date_coverage`（该档案确认已覆盖的股票代码列表）、`evidence_sha256`（相对动作清单所在目录的原档路径到哈希的映射）、`cash_distributions` 和 `share_distributions`。转换器核对原档哈希以及覆盖范围。确实查证无登记日事件时才能填写空事件列表。仅按除权除息日筛选的档案可辅助查证当日行情的调整，但不能证明同日股权登记的事件覆盖。缺少登记日证据时不生成转换文件。

登记日公司行动可用 `collect_record_actions` 查询东方财富同一张分红实施表，用股权登记日精确筛选并保存全市场分页、查询 URL、采集时间和原响应 SHA-256。分页数、总行数、登记日和原响应指纹均通过核验，且与当日持仓及可能交易的关注集合没有交集时，脚本自动写出动作清单。

```powershell
$collector = 'experiments.stock_50pct_20261201.forward_20261201.account.collect_record_actions'
.venv-paper/Scripts/python.exe -m $collector 2026-12-02 "$forward/market"
```

有匹配时，`record_date_coverage_YYYY-MM-DD.json` 列出待核实的原始行。逐项从交易所或上市公司实施公告核对实际派息和送转股上市日期，归档公告并将其哈希写入动作清单。若提供方没有返回可核验的分页与总数，则沿用上文的手工取证流程。12 月 1 日示范在 `record_date_demo`，查询得到 6 条、1 页，借用已封存的首日关注名单演示交叉核对，20 只关注股无交集。示范文件只对应 12 月 1 日登记日。
