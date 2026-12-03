"""Reconcile realized round trips and plot the continuously funded portfolios."""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = {"all_fixed": "固定保护线", "all_low3": "三日低点线", "all_selected": "两倍波幅线",
          "overseas_selected": "两倍波幅线＋海外提示"}


def main():
    accounts = pd.read_csv(HERE / "accounts.csv", dtype={"code": str}, parse_dates=["date"])
    seen = accounts[accounts.model.isin(MODELS)].copy()
    trips = []
    for (model, code), book in seen.groupby(["model", "code"]):
        cash_before = 100_000
        for row in book[book.order.ne(0)].itertuples():
            if row.order > 0:
                entry = row
            else:
                trips.append(dict(model=model, code=code, entry=entry.date, exit=row.date,
                                  buy_price=entry.fill, sell_price=row.fill, shares=entry.order,
                                  costs=entry.costs + row.costs, net_pnl=row.cash - cash_before))
                cash_before = row.cash
        assert book.shares.iloc[-1] == 0
    trips = pd.DataFrame(trips)
    balances = seen.groupby(["model", "date"]).nav.sum().unstack("model")
    np.testing.assert_allclose(trips.groupby("model").net_pnl.sum(), balances.iloc[-1].sort_index() - 200_000)
    trips.to_csv(HERE / "round_trips.csv", index=False)

    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    for key, color in zip(MODELS, ["#4a6477", "#b57532", "#126961", "#8076a3"]):
        ax.plot(balances.index, balances[key] / 10_000, label=MODELS[key], color=color,
                lw=2.4 if key == "all_selected" else 1.45, ls="--" if key == "overseas_selected" else "-")
    ax.axhline(20, lw=.55, color="#63717b")
    ax.axvline(pd.Timestamp("2026-08-19"), color="#8c949a", lw=.8, ls=":")
    ax.text(pd.Timestamp("2026-08-19"), .96, "  海外信号可比区间开始",
            transform=ax.get_xaxis_transform(), fontsize=8, va="top", color="#53616b")
    ax.set(ylabel="账户权益（万元）", title="20 万元低开策略的连续模拟净值")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(ncols=2, loc="upper left", frameon=False, fontsize=8)
    fig.savefig(HERE / "equity.png", dpi=160)


if __name__ == "__main__":
    main()
