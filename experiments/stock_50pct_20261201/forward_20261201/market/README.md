# 前瞻日线与中证800成分

首个封存交易意图使用 `vintages/6dc2b3121f35482210d02c7f78d5dd1268215f6765099f3ff40df514957dc7f2/` 里的字节。该目录含原版日线、成分、覆盖数据及 manifest。原始行情和统计报表由 manifest 的 `source_sha256` 用相对路径指向共享的 market 根目录，从该目录逐项核验即可。根目录是后续复核版。逐行对比见 `vintage_comparison_2026-12-01.json`，复核版与首版的 800 行核心字段相同，其中 4 行补充了分红实施来源文字。

2026-12-01 的主输入为 `bars_2026-12-01.csv`、`membership_2026-12-01.csv` 和 `manifest_2026-12-01.json`。DoltHub 冻结提交 `33nok484pemnga1u51tnvja862rfang1` 包含 5,578 条原始行情，其中 5 条为指数。规范化快照的 5,573 条 A 股成交记录与腾讯开高低收全部一致。两条北交所记录的成交额差额超过人民币 1 元，manifest 记录对应代码。成交量使用股，成交额使用人民币元。`adjusted_volume` 使用历史 Qlib 的复权手数口径。

Baostock 按 12 月 1 日查询得到沪深300的300只和中证500的500只，交集为空。带起止日期的 11 月 30 日历史 PIT 快照与 12 月 1 日名单一致。`provider_update_date` 保存服务端刷新日期，`date` 是本次名单查询的适用交易日。

800 名当日成分均有可衔接的复权日线。11 月 30 日冻结同源原始 OHLC 与既有缓存逐股一致。12 月 1 日通过腾讯昨收核验并与 iFinD 分红实施表对账，识别出10个实际变化的除权参考。历史 provider 的 932 只证券中，926 只有成交且完成衔接，5 只已退市，1 只旧代码已停止使用并有独立的现行代码报价。停牌依据 iFinD 报表，缺失依据当日有效源证据判定。全市场上市名录及非历史 provider 证券的历史复权尺度尚未独立核验，`market_complete` 保持为 `false`。

## 重跑或继续采集

从工作区执行以下 PowerShell 命令重建已保存的 12 月 1 日快照。

```powershell
$market = 'experiments/stock_50pct_20261201/forward_20261201/market'
.venv-paper/Scripts/python.exe -B "$market/build_20261201.py"
```

后续交易日从 DoltHub 的 investment_data master 查询 `SELECT HASHOF('master') AS hash`，确认目标日的 `final_a_stock_eod_price` 已发布并记录该提交。以实际目标日和紧邻前一交易日传入三个采集命令与构建命令。网络与 Baostock 安装属于一次性运行条件，PyPI 包版本为 `0.9.4`，包内版本号为 `00.9.40`。

```powershell
$market = 'experiments/stock_50pct_20261201/forward_20261201/market'
$dolt = 'https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master'
$day = '<目标交易日 YYYY-MM-DD>'
$previous = '<前一交易日 YYYY-MM-DD>'
$commit = (curl.exe -fsSG $dolt --data-urlencode "q=SELECT HASHOF('master') AS hash" | ConvertFrom-Json).rows[0].hash
curl.exe -fsSG $dolt --data-urlencode "q=SELECT COUNT(*) AS n FROM final_a_stock_eod_price AS OF '$commit' WHERE tradedate='$day'"
$parameters = @('--date', $day, '--previous-session', $previous, '--dolt-commit', $commit)
.venv-paper/Scripts/python.exe -B "$market/collect_20261201.py" dolt @parameters
.venv-paper/Scripts/python.exe -B "$market/collect_20261201.py" tencent @parameters
.venv-paper/Scripts/python.exe -B "$market/collect_20261201.py" membership @parameters
.venv-paper/Scripts/python.exe -B "$market/build_20261201.py" @parameters
```

运行构建前，从 iFinD 市场统计分别导出目标日的「最新停牌股票一览」和「分红实施」原始 MCP JSON 到 `market/<目标交易日>/ifindevents_raw.json`、`market/<目标交易日>/ifindcorp01_raw.json`。分红实施报表使用前一交易日为股权登记日，构建还会按明确的除权除息日筛选。停牌报表应按目标交易日提取。脚本将所有新原始快照保留在对应日期的目录，将标准化 CSV 和 manifest 按日期发布到 market 根目录供信号读取。同一路径已有不同内容时构建会报错，归档版本与已发布文件保持原字节。

腾讯是当日快照源，需在目标日收盘后采集。若 DoltHub 当晚尚未发布、后续有新入池证券缺乏复权锚点、上一日停牌后的复牌需要跨多日校准，或公司行为属于现金分红之外的类型，需补齐相应历史证据后重新生成。构建会保留未确认的状态或因子并反映在 manifest 的覆盖状态里。
