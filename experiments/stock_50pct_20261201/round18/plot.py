"""Show the common-capital equity curve and each stock's P&L."""
import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .freeze import HERE


def main():
    target = HERE / "test"
    names = json.loads((HERE / "design.json").read_bytes())["stocks"]
    books = pd.read_csv(target / "accounts.csv", parse_dates=["date"])
    passive = pd.read_csv(target / "passive_accounts.csv", parse_dates=["date"])
    nav = books.groupby(["date", "rule"]).nav.sum().unstack()
    nav["hold"] = passive.groupby("date").nav.sum()
    returns = pd.read_csv(target / "audit_stocks.csv", dtype={"code": str})
    pnl = returns[returns.rule.eq("atr2")].sort_values("net_pnl")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.3), width_ratios=[1.4, 1],
                                      layout="constrained")
    for column, name, color in (("atr2", "两倍波幅线", "#235c73"), ("fixed", "固定线", "#bc7435"),
                                ("hold", "买入持有", "#777b80")):
        left.plot(nav.index, nav[column] / 10_000, label=name, color=color,
                  lw=2.2 if column == "atr2" else 1.4)
    left.axhline(20, color="#889299", lw=.75, ls=":")
    left.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    left.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    left.set(ylabel="账户净值（万元）", title="20 万元在十只股票上连续回放")
    left.legend(frameon=False, fontsize=9)
    right.barh(pnl.code.map(names), pnl.net_pnl, color=["#a45a47" if value < 0 else "#2e7965"
                                                       for value in pnl.net_pnl])
    right.axvline(0, color="#515b60", lw=.8)
    right.set(xlabel="扣费后损益（元）", title="两倍波幅线的分股损益")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(target / "equity_and_stocks.png", dpi=155)


if __name__ == "__main__":
    main()
