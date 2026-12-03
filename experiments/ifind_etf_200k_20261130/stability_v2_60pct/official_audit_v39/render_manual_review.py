"""Render the already frozen, source-only review table for inspection."""

import hashlib
import json
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((OUT/"manual_review_manifest.json").read_text(encoding="utf-8"))
    assert sha(OUT/"manual_review.csv") == manifest["frozen_review_sha256"]
    review = pd.read_csv(OUT/"manual_review.csv", dtype=str).fillna("")
    sample = pd.read_csv(OUT/"blind_sample.csv", dtype=str).set_index("announcement_id")
    lines = ["# 原文盲审：固定样本", "",
             "人工表先于解析器对照冻结；哈希和每份原件哈希见 `manual_review_manifest.json`、`source_hashes.json`。",
             "基础样本按公告 ID 哈希选取 8 快报和 12 预告，并加入明确更正、600030 他方主体及更正配对原件，共 23 份。", "",
             "预告优先使用公告给出的归母同比区间中点；没有同比区间时，比较归母金额区间中点与上年同口径数。快报使用本期归母减上年归母并核对原文同比。", "",
             "| 代码 / 原文 | 报告期 | 披露 → 信号 → 开盘 | 判断 | 本期归母 / 上年 | 原文同比（%） | 文本证据行 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in review.itertuples():
        item = sample.loc[r.announcement_id]
        status = r.status+(" +" if r.sign == "1" else " −" if r.sign == "-1" else "")
        current = r.current_low if r.current_low == r.current_high else f"{r.current_low}–{r.current_high}"
        values = f"{current} / {r.prior} {r.amount_unit}" if current else "—"
        yoy = r.yoy_low_pct if r.yoy_low_pct == r.yoy_high_pct else f"{r.yoy_low_pct}–{r.yoy_high_pct}"
        lines.append(f"| [{r.code}]({item.source_url}) | {r.period_end} | {r.publication_date} → {r.signal_date} → {r.first_open} | {status} | {values} | {yoy or '—'} | [行 {r.evidence_lines}](source_text/{r.announcement_id}.txt) |")
    lines.extend(["", "重要限制：600030 公告是华夏基金数据而非上市公司归母；600188 原版单位误标，使用同日更正版并防止双计。2024 年 600754 预告有法定和重述两套比较，本表采用重述口径，两套方向均为正。", "",
                  "折内 t+1 开盘至 t+6 开盘的验证见 `timing_check.json`；每折最后六个信号日不可用。"])
    (OUT/"manual_review_notes.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("rendered", len(review), "rows", sha(OUT/"manual_review_notes.md"), flush=True)


if __name__ == "__main__":
    main()
