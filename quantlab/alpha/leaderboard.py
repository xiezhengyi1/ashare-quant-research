"""Build ``experiments/alpha_lab/LEADERBOARD.md`` from the trials ledger.

The ledger is append-only: one JSON line per *completed* experiment attempt, no
matter how bad the result.  The row count of the ledger IS the honest
``n_trials`` used for the Deflated Sharpe Ratio, so silently dropping failed
configurations would corrupt every significance number in the project.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT_ROOT = Path(__file__).resolve().parent.parent.parent / "experiments" / "alpha_lab"
LEDGER = OUT_ROOT / "trials.jsonl"

COLS = [
    ("name", "config"),
    ("ic", "IC"),
    ("rank_ic", "RankIC"),
    ("icir", "ICIR"),
    ("excess_ann_return", "超额(含成本)"),
    ("information_ratio", "超额IR"),
    ("excess_t_nw", "NW-t"),
    ("max_drawdown", "最大回撤"),
    ("avg_daily_turnover", "日换手"),
    ("ann_cost_drag", "成本拖累/年"),
    ("sharpe", "Sharpe"),
    ("dsr_excess", "DSR"),
]


def load_ledger() -> pd.DataFrame:
    if not LEDGER.exists():
        return pd.DataFrame()
    rows = []
    with open(LEDGER, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def _fmt(v, pct=False, nd=4):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f*100:.2f}%" if pct else f"{f:.{nd}f}"


def write_leaderboard(baseline_name: str | None = None) -> Path:
    df = load_ledger()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p = OUT_ROOT / "LEADERBOARD.md"
    if df.empty:
        p.write_text("# alpha-lab LEADERBOARD\n\n_还没有完成的实验。_\n", encoding="utf-8")
        return p

    base = None
    if baseline_name is not None and baseline_name in set(df["name"]):
        base = df[df["name"] == baseline_name].iloc[-1]
    elif "baseline" in set(df["name"].str.contains("base", case=False).map({True: "baseline"})):
        cand = df[df["name"].str.contains("base", case=False)]
        if len(cand):
            base = cand.iloc[0]

    lines = []
    lines.append("# alpha-lab LEADERBOARD\n")
    lines.append(
        "所有数字来自冻结的 `quantlab/core`（purged+embargoed walk-forward、含摩擦回测、"
        "Newey-West / PSR / DSR）。**样本外 hold-out 2024-01-01→2026-09-29 从未参与任何模型选择。**\n"
    )
    lines.append(f"- 已完成实验数（= DSR 的 `n_trials`）：**{len(df)}**")
    if base is not None:
        lines.append(
            f"- 基线 `{base['name']}`：IC={base['ic']:.4f} RankIC={base['rank_ic']:.4f} "
            f"ICIR={base['icir']:.3f} 超额={base['excess_ann_return']*100:.2f}% "
            f"IR={base['information_ratio']:.3f} 回撤={base['max_drawdown']*100:.2f}% "
            f"换手={base['avg_daily_turnover']*100:.2f}%"
        )
    lines.append("")
    lines.append("## 全量试验清单\n")
    header = "| " + " | ".join(h for _, h in COLS) + " | Δ超额 | ΔIR |"
    sep = "|" + "---|" * (len(COLS) + 2)
    lines.append(header)
    lines.append(sep)
    for _, r in df.iterrows():
        cells = []
        for k, _ in COLS:
            v = r.get(k)
            if k in ("excess_ann_return", "max_drawdown", "avg_daily_turnover", "ann_cost_drag"):
                cells.append(_fmt(v, pct=True))
            elif k == "name":
                cells.append(f"`{v}`")
            else:
                cells.append(_fmt(v))
        d_exc = d_ir = "-"
        if base is not None:
            d_exc = _fmt(float(r["excess_ann_return"]) - float(base["excess_ann_return"]), pct=True)
            d_ir = _fmt(float(r["information_ratio"]) - float(base["information_ratio"]))
        lines.append("| " + " | ".join(cells) + f" | {d_exc} | {d_ir} |")
    lines.append("")
    lines.append("## 逐项结论（含负面结果）\n")
    lines.append("_见各实验目录 `metrics.json`；本条由人工/脚本随实验推进补齐。_")
    lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


if __name__ == "__main__":
    print(write_leaderboard())
