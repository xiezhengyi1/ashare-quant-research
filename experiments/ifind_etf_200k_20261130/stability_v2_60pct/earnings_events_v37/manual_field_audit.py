"""Manually transcribed fields for the fixed nine-document PDF probe."""

import json
import re
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
REVIEW = {
    ("SH600022", "2024-07-12"): dict(profit_kind="range", profit_low=-104000., profit_high=-89000.,
        yoy_kind="range", yoy_low=-316.58, yoy_high=-256.5, qualifier="原文利润区间顺序为 -89000 至 -104000；同比为降低", tokens=["-89,000", "-104,000", "256.5%", "316.58%"]),
    ("SH600392", "2024-07-12"): dict(profit_kind="range", profit_low=-7200., profit_high=-4800.,
        yoy_kind="not_disclosed", qualifier="原文给利润同比减少金额，未给归母同比百分比", tokens=["-4,800", "-7,200", "13,197.65", "15,597.65"]),
    ("SZ000423", "2024-07-12"): dict(profit_kind="range", profit_low=69500., profit_high=76000.,
        yoy_kind="range", yoy_low=31., yoy_high=43., qualifier="盈利及同比增长区间", tokens=["69,500", "76,000", "31%", "43%"]),
    ("SH600129", "2025-01-24"): dict(profit_kind="approx_point", profit_point=15640.,
        yoy_kind="approx_point", yoy_point=-80.98, qualifier="初告；同比降幅约 80.98%", tokens=["15,640", "80.98%"]),
    ("SH600129", "2025-03-27"): dict(profit_kind="approx_point", profit_point=2665.27,
        yoy_kind="approx_point", yoy_point=-96.76, qualifier="更正；同文也重复初告 15640 万元与降幅 80.98%", tokens=["2,665.27", "96.76%", "15,640", "80.98%"]),
    ("SZ000728", "2025-01-11"): dict(profit_kind="flash_point", profit_point=228468.97,
        yoy_kind="point", yoy_point=22.33, qualifier="业绩快报；按表中归母净利润，非扣非值", tokens=["228,468.97", "22.33%"]),
    ("SZ000729", "2025-07-08"): dict(profit_kind="range", profit_low=106150., profit_high=113732.,
        yoy_kind="range", yoy_low=40., yoy_high=50., qualifier="归母盈利和同比增长区间", tokens=["106,150", "113,732", "40.00%", "50.00%"]),
    ("SH600022", "2025-07-09"): dict(profit_kind="approx_point", profit_point=1271.,
        yoy_kind="not_disclosed", qualifier="扭亏为盈，仅给同比增利金额，未给归母同比百分比", tokens=["1271", "9.81", "扭亏为盈"]),
    ("SH600378", "2025-07-09"): dict(profit_kind="range", profit_low=59000., profit_high=65000.,
        yoy_kind="two_restated_bases", qualifier="归母同比：重述前 +59.30% 至 +75.50%；重述后 +10.00% 至 +21.18%",
        yoy_before_low=59.30, yoy_before_high=75.50, yoy_after_low=10., yoy_after_high=21.18,
        tokens=["59,000.00", "65,000.00", "59.30%", "75.50%", "10.00%", "21.18%"]),
}


def main():
    sources = json.loads((HERE / "pdf_sample_sources.json").read_text(encoding="utf-8"))
    records = []
    for item in sources:
        key = (item["code"], item["disclosure_date"])
        fields = REVIEW[key].copy()
        tokens = fields.pop("tokens")
        text = re.sub(r"\s+", "", (HERE / "pdf_samples" / item["pdf"].replace(".pdf", ".txt")).read_text(encoding="utf-8"))
        assert all(token in text for token in tokens), (key, tokens)
        records.append(dict(code=item["code"], disclosure_date=item["disclosure_date"], fold=item["signal_fold"],
                            first_allowed_close_signal=item["first_allowed_close_signal"],
                            earliest_simulated_open=item["earliest_simulated_open"],
                            period=item["title_report_period"], version=item["version"],
                            announcement_id=item["announcement_id"], source_url=item["source_url"],
                            pdf_sha256=item["pdf_sha256"], profit_unit="万元", **fields,
                            checked_tokens=tokens))
    (HERE / "manual_field_review.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    frame = pd.DataFrame(records)
    frame.to_csv(HERE / "manual_field_review.csv", index=False)
    counts = frame.groupby("fold").agg(documents=("code", "size"),
        profit_available=("profit_kind", "count"),
        direct_yoy_available=("yoy_kind", lambda x: x.ne("not_disclosed").sum()))
    unique = frame.drop_duplicates(["fold", "code", "period"]).groupby("fold").size()
    counts["unique_company_period"] = unique
    counts.to_csv(HERE / "manual_field_by_fold.csv")
    print(counts.to_string(), flush=True)


if __name__ == "__main__":
    main()
