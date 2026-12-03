"""Plot the frozen integer-share simulation, matched equity pool, and drawdown."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import pandas as pd

from quantlab.core.io import Panel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    args = argparse.ArgumentParser()
    args.add_argument("provider", type=Path)
    args.add_argument("account", type=Path)
    cfg = args.parse_args()
    account = pd.read_csv(cfg.account, parse_dates=["date"]).query("phase == 0 and case == 'base'").set_index("date")
    assert str(account.index[-1].date()) == "2026-11-30"
    panel = Panel(cfg.provider)
    codes = panel.codes("csi800_pit")
    frames = {name:panel.load(name,codes=codes,start="2025-01-02",end=account.index[-1],use_cache=False)
              for name in ("close","volume","amount")}
    observed = frames["close"].gt(0) & frames["volume"].gt(0)
    eligible = (observed & observed.cumsum().ge(120) & frames["amount"].rolling(20).median().ge(50_000)
                & panel.instruments("csi800_pit").mask(observed.index,codes))
    close = frames["close"].where(frames["volume"].gt(0)).loc[account.index]
    pool_returns = close.ffill().pct_change(fill_method=None).where(eligible.loc[account.index].shift(1)).mean(axis=1)
    assert pool_returns.iloc[1:].notna().all()
    pool_returns.iloc[0] = 0.
    series = pd.DataFrame({"账户":account.nav/200000,"股票池等权":(1+pool_returns).cumprod()})
    series["账户回撤"] = series["账户"] / series["账户"].cummax() - 1
    series["实际股票仓位"] = account.market_value / account.nav
    series.to_csv(OUT / "daily_comparison.csv",encoding="utf-8-sig",index_label="日期")
    monthly = series[["账户","股票池等权"]].resample("ME").last()
    monthly_ret = monthly.pct_change()
    monthly_ret.iloc[0] = monthly.iloc[0]-1
    monthly_ret.to_csv(OUT / "monthly_returns.csv",encoding="utf-8-sig",index_label="月末")
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,dd)=plt.subplots(2,1,sharex=True,figsize=(8,5.7),height_ratios=[2.1,1],layout="constrained")
    for col,color in [("账户","#194f81"),("股票池等权","#948266")]:
        ax.plot(series.index,(series[col]-1),label=col,linewidth=2.1,color=color)
    ax.axhline(.50,linestyle=":",linewidth=1.4,color="#884c26",label="50% 收益目标")
    ax.set_title("60 日动量选股   ·   2026 年 1 月 5 日至 11 月 30 日",loc="left",fontsize=15,pad=12)
    ax.set_ylabel("累计收益")
    ax.legend(loc="best",ncol=3,frameon=False,fontsize=9)
    dd.fill_between(series.index,series["账户回撤"],0,color="#9e4f59",alpha=.72)
    dd.set_ylabel("账户回撤")
    for a in (ax,dd):
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.grid(axis="y",alpha=.18)
        a.spines[["left","bottom"]].set_color("#a3a5a7")
        a.margins(x=.01)
    dd.xaxis.set_major_locator(mdates.MonthLocator())
    dd.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    dd.set_xlim(pd.Timestamp("2026-01-01"),series.index[-1])
    fig.savefig(OUT / "holdout_equity.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
