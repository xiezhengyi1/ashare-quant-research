"""Record source-based classifications for the first ten fixed differences."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent

# code, official classification, source IDs, evidence lines, explanation
DECISIONS = [
    ("600519", "parent_forecast_in_operating_notice", "1222206660", "13-24", "2024年度预计归母净利润约857亿元，同比增14.67%；标题为生产经营情况。"),
    ("688082", "revenue_only", "1222332971", "19-26,42-44", "2024年度和2025年度预测仅见营业收入，未见归母利润。"),
    ("600048", "parent_forecast_and_flash", "1222363254", "12-16,25-33,36-46", "2024年度预告暨快报，归母501607.97万元，上年1206715.68万元。"),
    ("603296", "parent_forecast_in_operating_notice", "1222387748", "13-19", "2024年度预计归母28.5–29.0亿元，同比5.3%–7.1%；标题为经营数据。"),
    ("600765", "total_profit_forecast_not_parent", "1222962729;1222962752", "摘要1-11,357-359;全文1327-1334", "2024年报全文预测2025全年收入115亿元、利润总额13亿元，未给归母预测。"),
    ("600875", "unknown_parent_attribution", "1222970619", "12-28", "标题为一季度业绩快报，正文仅写净利润11.3–12.3亿元、上年9.8亿元，未明确归母。"),
    ("600104", "parent_forecast_in_operating_notice", "1223023089", "10-13,16-26", "2025年一季度预计归母30–32亿元，上年27.1亿元。"),
    ("601377", "parent_flash_two_periods", "1223027473;1223027472", "2024年报:14-23;2025Q1:14-23", "同日分别为2024年度与2025一季度两份归母业绩快报，不应按日期合并报告期。"),
    ("603986", "revenue_only", "1223027176", "11-13,27-30", "主要经营情况仅给2025年一季度营业收入，未给归母净利润。"),
    ("600016", "revenue_only", "1223032569", "17-21", "一季度经营公告仅给营业收入同比增长超过7%，未给归母净利润。"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    fixed = pd.read_csv(OUT/"fixed_differences.csv", dtype=str).head(10)
    assert fixed.code.tolist() == [r[0] for r in DECISIONS]
    sources = {x["announcement_id"]: x for x in json.loads((OUT/"first10_pdf_sources.json").read_text(encoding="utf-8"))}
    annual = json.loads((OUT/"annual_full_source_600765.json").read_text(encoding="utf-8"))
    sources[annual["announcement_id"]] = annual
    output = []
    for row, decision in zip(fixed.itertuples(), DECISIONS):
        code, classification, ids, lines, explanation = decision
        docs = [sources[ident] for ident in ids.split(";")]
        assert all(d["code"] == code and sha(OUT/"official_documents"/f'{d["announcement_id"]}.pdf') == d["pdf_sha256"] for d in docs)
        output.append(dict(code=code, publication_date=row.publication_date, vendor_kind=row.kind,
                           official_class=classification, pdf_ids=ids,
                           official_urls=";".join(d["url"] for d in docs),
                           pdf_sha256=";".join(d["pdf_sha256"] for d in docs),
                           evidence_lines=lines, explanation=explanation))
    target = OUT/"first10_adjudication.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    manifest = dict(rows=len(output), fixed_differences_sha256=sha(OUT/"fixed_differences.csv"),
                    source_manifest_sha256=sha(OUT/"first10_pdf_sources.json"),
                    annual_full_source_sha256=sha(OUT/"annual_full_source_600765.json"), adjudication_sha256=sha(target))
    (OUT/"first10_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
