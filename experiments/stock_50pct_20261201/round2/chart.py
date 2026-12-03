"""Plot the one locked portfolio with its eligible-stock benchmark."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from .book import prepare

HERE = Path(__file__).resolve().parent
TITLES = {"A_persistent":"持续相对强势","B_absorption":"下跌后放量承接",
          "C_ridge001":"五因子岭回归（λ=0.01）","C_ridge010":"五因子岭回归（λ=0.10）"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("daily",type=Path)
    args = parser.parse_args()
    model = json.loads((HERE/"outputs/freeze.json").read_text(encoding="utf8"))["selected"]
    account = pd.read_csv(args.daily,parse_dates=["date"]).set_index("date")
    provider = HERE.parent/"data_audit/test_csi800_2025_20261130_dolt"
    _, benchmark = prepare(provider, account.index[-1])
    bench = benchmark.loc[account.index]
    s = pd.DataFrame({"strategy":account.nav/200000-1,"pool":bench/bench.iloc[0]-1,
                      "drawdown":account.nav/account.nav.cummax()-1},index=account.index)
    s.to_csv(HERE/"outputs/daily_comparison.csv",index_label="date")
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,dd) = plt.subplots(2,1,figsize=(8,5),sharex=True,height_ratios=(2,1),layout="constrained")
    ax.plot(s.index,s.strategy,label="整手模拟账户",color="#184f77",linewidth=2)
    ax.plot(s.index,s.pool,label="合资格股票池等权",color="#97845d",linewidth=1.6)
    ax.axhline(.5,color="#ad6337",linestyle=":",linewidth=1.4,label="50% 收益目标")
    ax.set_title(f"{TITLES[model]}  ·  2026 年 1 月 5 日至 11 月 30 日",loc="left",fontsize=14)
    ax.set_ylabel("累计收益")
    ax.legend(frameon=False,ncol=3,fontsize=9)
    dd.fill_between(s.index,s.drawdown,0,color="#a56771",alpha=.8)
    dd.set_ylabel("账户回撤")
    for axis in (ax,dd):
        axis.grid(axis="y",alpha=.2)
        axis.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    dd.xaxis.set_major_locator(mdates.MonthLocator())
    dd.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    dd.set_xlim(pd.Timestamp("2026-01-01"),s.index[-1])
    fig.savefig(HERE/"outputs/equity.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
