"""Record direct original-document adjudications of the 37 fixed differences."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent
PANEL = OUT.parent/"earnings_panel_v38/held_provider_candidates.csv"

# code, date, vendor kind, broad category, specific type, IDs, evidence, conclusion
DECISIONS = [
    ("600519","2025-01-03","forecast","parent","forecast_in_operating_notice","1222206660","13-24","2024全年预计归母约857亿元、同比增14.67%；标题不含业绩预告。"),
    ("688082","2025-01-15","forecast","revenue_or_operating","operating_forecast","1222332971","19-26,42-44","2024及2025预测均为营业收入，未给归母利润。"),
    ("600048","2025-01-18","flash","parent","forecast_and_flash","1222363254","12-16,25-33,36-46","2024全年归母501607.97万元、上年1206715.68万元；预告暨快报。"),
    ("603296","2025-01-22","forecast","parent","forecast_in_operating_notice","1222387748","13-19","2024全年预计归母28.5–29.0亿元、同比5.3%–7.1%。"),
    ("600765","2025-03-31","forecast","revenue_or_operating","annual_report_total_profit_forecast","1222962729;1222962752","摘要1-11,357-359;全文1327-1334","2024年报全文预测2025全年收入115亿元、利润总额13亿元，未给归母预测。"),
    ("600875","2025-04-01","forecast","unknown","flash_with_unattributed_net_profit","1222970619","12-28","标题业绩快报；预计净利润11.3–12.3亿元，但原文未明确归母。"),
    ("600104","2025-04-08","forecast","parent","forecast_in_operating_notice","1223023089","10-13,16-26","2025Q1预计归母30–32亿元，上年27.1亿元。"),
    ("601377","2025-04-08","flash","parent","two_distinct_parent_flashes","1223027473;1223027472","两份14-23","同日两份真实快报，分别为2024全年与2025Q1，报告期不可合并。"),
    ("603986","2025-04-08","forecast","revenue_or_operating","operating_notice","1223027176","11-13,27-30","一季度仅给营业收入，未给归母净利润。"),
    ("600016","2025-04-09","forecast","revenue_or_operating","operating_notice","1223032569","17-21","一季度公告仅给营业收入增幅，未给归母净利润。"),
    ("600584","2025-04-09","forecast","parent","forecast_in_combined_notice","1223031694","52-59","2025Q1预计归母约2.00亿元、上年1.35亿元；同文另含2024全年快报。"),
    ("600895","2025-04-09","forecast","parent","forecast_in_operating_notice","1223030617","13-16,19-29","2025Q1预计归母2.7–3.3亿元、上年1.19亿元。"),
    ("601138","2025-04-09","forecast","parent","forecast_in_operating_notice","1223028898","14-19","2025Q1预计归母52–53亿元、同比增24.4%–26.8%。"),
    ("600755","2025-04-16","flash","parent","forecast_and_flash","1223100670;1223100668","全年11-15,37-47,70-76;一季11-16","同日2024全年预告暨快报和2025Q1预告；永续债利息口径须保留。"),
    ("688235","2025-05-08","flash","parent","preliminary_financial_notice","1223490711","15-21,29-40","2025Q1归母-94503千元，上年-1908056千元；亏损收窄。"),
    ("688362","2025-06-18","forecast","revenue_or_operating","operating_notice","1223899681","13-19","2025H1仅给营业收入区间。"),
    ("600048","2025-07-15","flash","parent","forecast_and_flash","1224163675","10-14,23-32,35-45","2025H1归母273453.06万元，上年741987.53万元。"),
    ("600325","2025-07-15","flash","parent","forecast_with_preliminary_table","1224164709;1224164710","预告15-32,35-52;经营20-22","同日正式标题为业绩预告，表列归母16833万元；经营简报仅销售数据。"),
    ("603296","2025-07-15","forecast","parent","forecast_in_operating_notice","1224162011","13-18","2025H1预计归母18.7–19.0亿元、同比44.8%–47.2%。"),
    ("688615","2025-07-22","forecast","revenue_or_operating","operating_notice","1224237182","16-20","2025H1只给营业收入。"),
    ("688728","2025-07-22","forecast","revenue_or_operating","operating_notice","1224236983","13-17","2025H1只给营业收入。"),
    ("688123","2025-07-29","forecast","parent","preliminary_parent_in_operating_notice","1224316627","12-20,24-33","2025H1初步归母2.05亿元，同比增43.50%；未单列正式预告标题。"),
    ("688484","2025-07-31","forecast","parent","forecast_in_operating_notice","1224342847","12-18,24-38,47-50","2025H1预计归母10886.05–13316.05万元，同比下降47.03%–35.09%。"),
    ("600028","2025-08-01","forecast","parent","forecast_in_financial_notice","1224353303","15-21,29-41,53-55","2025H1预计归母201–216亿元，上年357.03亿元。"),
    ("688521","2025-08-02","forecast","unknown","revenue_and_unattributed_loss","1224366426","16-22,28-35","仅给第二季度收入及未明确归属的亏损环比收窄，无可比归母。"),
    ("603501","2025-08-05","forecast","parent","forecast_in_operating_notice","1224386105","10-14,19-29,45-48","2025H1预计归母190597.02–204597.02万元、同比增39.43%–49.67%。"),
    ("688235","2025-08-07","flash","parent","preliminary_financial_notice","1224414281","15-21,29-40","2025H1归母449784千元，上年-2877389千元。"),
    ("688235","2025-08-07","forecast","revenue_or_operating","annual_operating_forecast","1224414282","18-27,32-52","2025全年预测调整仅含收入、费用、毛利与现金流，未给归母预测。"),
    ("600760","2025-08-19","forecast","parent","forecast_in_financial_notice","1224504867","10-20","2025H1预计归母113641.33万元、同比下降29.78%。"),
    ("600282","2025-08-20","flash","parent","periodic_and_operating_financial_data","1224519335;1224518934;1224518946","经营原件15-24;更正15-24,40-64;中报80-83","同日中报与经营公告均含2025H1归母；更正的是产销表，非两次独立归母快报。"),
    ("688256","2025-08-29","forecast","revenue_or_operating","risk_notice_revenue_forecast","1224613794","19-26","风险公告只预测全年营收50–70亿元，未给归母利润。"),
    ("688521","2025-10-09","forecast","unknown","revenue_and_unattributed_loss","1224697547","16-25,34-47","第三季度收入与未明确归属的亏损同比收窄，未给可比归母。"),
    ("600150","2025-10-21","forecast","parent","forecast_in_financial_notice","1224721680","11-17,34-42,48-52","2025前三季预计归母555000–615000万元；有重述和原披露两种基准。"),
    ("688469","2025-10-28","forecast","parent","qualitative_full_year_forecast_in_quarterly_report","1224744089","232-247","第三季报告明确预计2025全年归母同比持续减亏；属定性预期，无金额区间。"),
    ("002821","2025-10-31","forecast","unknown","quarterly_report_no_matching_full_year_forecast","1224770104","2-12,38-50","同日为2025三季报，列前三季实际归母；未找到厂商2025全年归母预告。"),
    ("688235","2025-11-07","flash","parent","preliminary_financial_notice","1224791490","16-23,31-49","前三季归母1138596千元；本公告同比栏为不适用，上年可比金额未在该表给出。"),
    ("688235","2025-11-07","forecast","revenue_or_operating","annual_operating_forecast","1224791580","16-27,30-55","2025全年预测调整涉及收入、费用、毛利和现金流，未给归母预测。"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    fixed = pd.read_csv(OUT/"fixed_differences.csv", dtype=str)
    source_list = json.loads((OUT/"first10_pdf_sources.json").read_text(encoding="utf-8"))
    source_list += json.loads((OUT/"remaining_pdf_sources.json").read_text(encoding="utf-8"))
    source_list.append(json.loads((OUT/"annual_full_source_600765.json").read_text(encoding="utf-8")))
    sources = {item["announcement_id"]: item for item in source_list}
    provider = pd.read_csv(PANEL, dtype=str)
    provider["kind"] = provider.kind.replace({"express": "flash"})
    lookup = {(r[0], r[1], r[2]): r for r in DECISIONS}
    assert len(lookup) == len(fixed) == 37
    results = []
    for row in fixed.itertuples():
        key = (row.code, row.publication_date, row.kind)
        code, date, kind, category, typ, ids, evidence, explanation = lookup[key]
        docs = [sources[ident] for ident in ids.split(";")]
        for d in docs:
            assert d["code"] == code and f"/{date}/" in d["url"]
            pdf = OUT/"official_documents"/f'{d["announcement_id"]}.pdf'
            assert sha(pdf) == d["pdf_sha256"] and sha(pdf.with_suffix(".txt")) == d["text_sha256"]
        group = provider.loc[provider.code.eq(code) & provider.publication_date.eq(date) & provider.kind.eq(kind)]
        assert not group.empty
        results.append(dict(code=code, publication_date=date, vendor_kind=kind,
                            vendor_periods=";".join(sorted(set(group.period_end))), category=category, official_type=typ,
                            pdf_ids=ids, official_urls=";".join(d["url"] for d in docs),
                            pdf_sha256=";".join(d["pdf_sha256"] for d in docs),
                            evidence_lines=evidence, explanation=explanation))
    target = OUT/"all37_adjudication.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    manifest = dict(rows=len(results), categories=dict(Counter(x["category"] for x in results)),
                    fixed_differences_sha256=sha(OUT/"fixed_differences.csv"), provider_candidates_sha256=sha(PANEL),
                    output_sha256=sha(target), query_all_sha256=sha(OUT/"query_all.json"),
                    source_manifests=[sha(OUT/name) for name in ("first10_pdf_sources.json", "remaining_pdf_sources.json", "annual_full_source_600765.json")],
                    note="Parent category can include qualitative or nonstandard-title information; source type and comparability are separately recorded.")
    (OUT/"all37_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
