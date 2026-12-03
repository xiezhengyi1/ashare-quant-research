from itertools import combinations
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates, font_manager, ticker


HERE = Path(__file__).resolve().parent
MODELS = ("peer_diffusion", "own_reversal")
calendar = pd.read_csv(
    HERE.parent / "round4" / "diffusion" / "continuous_peer_diffusion.csv",
    usecols=["date"],
    parse_dates=["date"],
)["date"]
sessions = pd.Series(calendar.index, index=calendar)
windows = pd.concat(
    [pd.read_csv(HERE / f"cash_starts_{model}.csv", parse_dates=["start", "end"])
     for model in MODELS],
    ignore_index=True,
)
windows["start_index"] = windows["start"].map(sessions)
windows["end_index"] = windows["end"].map(sessions)
assert (windows["end_index"] - windows["start_index"] == 218).all()
windows["calendar_mod5"] = windows["start_index"] % 5
windows["hit_50pct"] = windows["net"] >= 0.50
grouped = windows.groupby(["model", "calendar_mod5"], sort=False)
summary = grouped.agg(
    windows=("net", "size"),
    cold_hits_ge_50pct=("hit_50pct", "sum"),
    cold_median_net_return=("net", "median"),
    cold_worst_drawdown=("drawdown", "min"),
    continuous_hits_ge_50pct=("continuous", lambda returns: (returns >= 0.50).sum()),
    continuous_median_net_return=("continuous", "median"),
)
assert summary["windows"].eq(30).all()
summary.to_csv(HERE / "start_calendar.csv", encoding="utf-8-sig")
print(summary.to_string())

peer = windows.loc[windows["model"].eq("peer_diffusion")].sort_values("start_index")
hits = peer.loc[peer["hit_50pct"]]
spans = list(zip(hits["start_index"], hits["end_index"]))
overlaps = [min(end1, end2) - max(start1, start2) + 1
            for (start1, end1), (start2, end2) in combinations(spans, 2)]
common_first, common_last = hits["start_index"].max(), hits["end_index"].min()
print(f"hits={len(hits)} pairwise={min(overlaps)}..{max(overlaps)} "
      f"common={common_last - common_first + 1} "
      f"from {calendar.iloc[common_first].date()} to {calendar.iloc[common_last].date()}")
peak_index = peer.loc[peer["net"].idxmax(), "start_index"]
print(peer.loc[peer["start_index"].between(peak_index - 1, peak_index + 1),
               ["start", "end", "net", "continuous", "drawdown"]].to_string(index=False))

font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
ax.plot(peer["start"], peer["net"], color="#14697a", linewidth=1.35, label="20 万元现金启动")
ax.plot(peer["start"], peer["continuous"], color="#707984", linewidth=1.4, label="连续账户滚动")
ax.axhline(0.5, color="#a84429", linewidth=1.1, linestyle="--", label="50% 净收益门槛")
ax.scatter(hits["start"], hits["net"], color="#a84429", s=20, zorder=4,
           label="现金启动达标")
ax.set_title("同行补涨策略的 219 个交易日训练窗口", loc="left", fontsize=15)
ax.set_xlabel("窗口起始日期")
ax.set_ylabel("扣费净收益")
ax.xaxis.set_major_locator(dates.MonthLocator())
ax.xaxis.set_major_formatter(dates.DateFormatter("%Y-%m"))
ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
ax.grid(axis="y", color="#e2e7e9")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", ncols=2, frameon=False, fontsize=9)
fig.savefig(HERE / "starts_diagnostic.png", dpi=180)
