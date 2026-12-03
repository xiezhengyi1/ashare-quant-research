"""Freeze manual judgments made solely from the selected official texts."""

import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from experiments.ifind_etf_200k_20261130.stability_new_listings_v12 import inputs


OUT = Path(__file__).resolve().parent
PDFS = OUT.parent/"earliest_official_v38/official_documents"

# id, company, status, period end, low/high current, prior, unit, low/high yoy, evidence lines, note
JUDGMENTS = [
    ("1221396145", "曙光信息产业股份有限公司", "known", "2024-09-30", "767970600.49", "767970600.49", "750275354.57", "元", "2.36", "2.36", "1,6-7,21-29", "前三季度归母，非扣非"),
    ("1220739341", "招商局蛇口工业区控股股份有限公司", "known", "2024-06-30", "141727.22", "141727.22", "215280.03", "万元", "-34.17", "-34.17", "1,5-6,16-22", "归母下降，扣非方向不同"),
    ("1221366857", "国网信息通信股份有限公司", "known", "2024-09-30", "29811.08", "29811.08", "34244.57", "万元", "-12.95", "-12.95", "1,5-6,18-28,56-61", "报告期明确为1—9月"),
    ("1220648199", "厦门钨业股份有限公司", "known", "2024-06-30", "101516.32", "101516.32", "79131.05", "万元", "28.29", "28.29", "1,5-6,19-30", "归母上升"),
    ("1220625002", "金堆城钼业股份有限公司", "known", "2024-06-30", "150159.56", "150159.56", "149276.44", "万元", "0.59", "0.59", "1,5-6,13-24", "归母上升，扣非下降"),
    ("1221367781", "北京天坛生物制品股份有限公司", "known", "2024-09-30", "105171.95", "105171.95", "88740.04", "万元", "18.52", "18.52", "1,3-4,11-20", "前三季度归母"),
    ("1220627969", "国元证券股份有限公司", "known", "2024-06-30", "100016.93", "100016.93", "91391.73", "万元", "9.44", "9.44", "1,6-7,19-25", "归母上升"),
    ("1220701375", "宁波拓普集团股份有限公司", "known", "2024-06-30", "1451618624.71", "1451618624.71", "1094024695.52", "元", "32.69", "32.69", "1,4-5,11-12,18-29", "归母上升"),
    ("1220804863", "中信证券股份有限公司", "ineligible", "2024-06-30", "", "", "", "", "", "", "1,4-5,10-20", "公告内容为控股子公司华夏基金，非中信证券合并归母"),
    ("1220927394", "兖矿能源集团股份有限公司", "ineligible", "2024-06-30", "7568315", "7568315", "11072063", "原文误标元", "-31.64", "-31.64", "1,6-7,21-32,60-61", "同日更正版1220927968覆盖；原表误标单位元"),
    ("1220927968", "兖矿能源集团股份有限公司", "known", "2024-06-30", "7568315", "7568315", "11072063", "千元", "-31.64", "-31.64", "1,6-7,21-32", "更正版单位千元，取代同日原版"),
    ("1220653711", "宁波江丰电子材料股份有限公司", "known", "2024-06-30", "15298.88", "16828.77", "15298.88", "万元", "0.00", "10.00", "1,5-6,12-22", "原文归母同比中点5%，不用扣非"),
    ("1220614303", "深圳市机场股份有限公司", "known", "2024-06-30", "14563", "19563", "-5510", "万元", "", "", "1,5-6,15-25", "无归母同比区间；上年亏损按金额中点比较"),
    ("1220663621", "株洲中车时代电气股份有限公司", "known", "2024-06-30", "150684", "150684", "115417", "万元", "30.56", "30.56", "1,8-9,15-29,37-41", "原文单点归母同比30.56%"),
    ("1220627624", "北京钢研高纳科技股份有限公司", "known", "2024-06-30", "16059", "19627", "15421", "万元", "4.14", "27.28", "1,5-6,13-25", "原文归母同比区间"),
    ("1220625608", "上海锦江国际酒店股份有限公司", "known", "2024-06-30", "80000", "85000", "53255.45", "万元", "50.22", "59.61", "1-7,14-19,34-41,50-56", "以上年重述后口径；法定披露52312.13万元、同比52.93%至62.49%，方向同为正"),
    ("1220640148", "华海清科股份有限公司", "known", "2024-06-30", "42500", "44500", "37409.73", "万元", "13.61", "18.95", "1,6-7,20-22,45-49", "归母同比区间，不使用营收或扣非"),
    ("1220625905", "北京石头世纪科技股份有限公司", "known", "2024-06-30", "100000", "120000", "73942.02", "万元", "35.24", "62.29", "1,4-5,12-20,27-29", "归母同比区间"),
    ("1220627609", "天水华天科技股份有限公司", "known", "2024-06-30", "19000", "23000", "6287.86", "万元", "202.17", "265.78", "1,3-4,9-21", "归母同比区间，不使用扣非"),
    ("1221508432", "天齐锂业股份有限公司", "known", "2024-09-30", "-585000", "-545000", "809851.38", "万元", "", "", "1,4-6,11-19,25-30", "前三季度亏损区间中点比较；不混用单三季度"),
    ("1221367805", "瑞芯微电子股份有限公司", "known", "2024-09-30", "34000", "36000", "7732", "万元", "339.75", "365.62", "1,4-5,14-21,28-30,39-50", "前三季度同比区间；不混用单三季度"),
    ("1220712427", "锦州神工半导体股份有限公司", "known", "2024-06-30", "200", "400", "-2369.95", "万元", "", "", "1,5-6,12-22,24-26", "上年亏损且无归母同比区间；用金额中点比较"),
    ("1220625650", "歌尔股份有限公司", "known", "2024-06-30", "118103.16", "126539.10", "42179.70", "万元", "180", "200", "1,4-5,10-17", "归母同比中点190%，不使用扣非"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direction(value):
    return (value > 0)-(value < 0)


def main():
    sample = pd.read_csv(OUT/"blind_sample.csv", dtype=str).set_index("announcement_id")
    source = {x["announcement_id"]: x for x in json.loads((OUT/"source_hashes.json").read_text(encoding="utf-8"))}
    assert len(JUDGMENTS) == len(sample) == 23 and {r[0] for r in JUDGMENTS} == set(sample.index)
    sessions = inputs("train")[0].index
    result = []
    for ident, company, status, period, low, high, prior, unit, yoy_low, yoy_high, evidence, note in JUDGMENTS:
        meta = sample.loc[ident]
        text = (OUT/"source_text"/f"{ident}.txt").read_text(encoding="utf-8")
        assert company in text and str(meta.code) in text
        assert sha(PDFS/f"{ident}.pdf") == source[ident]["pdf_sha256"]
        assert sha(OUT/"source_text"/f"{ident}.txt") == source[ident]["text_sha256"]
        idx = sessions.searchsorted(pd.Timestamp(meta.publication_date), side="right")
        assert [meta.signal_date, meta.first_open] == sessions[idx:idx+2].strftime("%Y-%m-%d").tolist()
        sign, basis, midpoint = "", "", ""
        if status == "known":
            if meta.kind == "flash":
                midpoint = str(Decimal(low)-Decimal(prior))
                sign, basis = direction(Decimal(midpoint)), "actual_parent_net_profit_difference"
                assert not yoy_low or direction(Decimal(yoy_low)) == sign
            elif yoy_low:
                midpoint = str((Decimal(yoy_low)+Decimal(yoy_high))/2)
                sign, basis = direction(Decimal(midpoint)), "reported_parent_yoy_midpoint"
            else:
                midpoint = str((Decimal(low)+Decimal(high))/2-Decimal(prior))
                sign, basis = direction(Decimal(midpoint)), "forecast_parent_amount_midpoint_difference"
            assert sign in (-1, 1)
        result.append(dict(announcement_id=ident, code=meta.code, company=company, kind=meta.kind,
                           status=status, sign=sign, period_end=period, publication_date=meta.publication_date,
                           signal_date=meta.signal_date, first_open=meta.first_open,
                           current_low=low, current_high=high, prior=prior, amount_unit=unit,
                           yoy_low_pct=yoy_low, yoy_high_pct=yoy_high, sign_basis=basis,
                           sign_midpoint=midpoint, evidence_lines=evidence, note=note))
    target = OUT/"manual_review.csv"
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    manifest = dict(sample_sha256=sha(OUT/"blind_sample.csv"), source_hashes_sha256=sha(OUT/"source_hashes.json"),
                    frozen_review_sha256=sha(target), review_code_sha256=sha(Path(__file__)),
                    judgments=len(result), status_counts=pd.Series([r["status"] for r in result]).value_counts().to_dict(),
                    known_signs=pd.Series([r["sign"] for r in result if r["status"] == "known"]).value_counts().to_dict())
    (OUT/"manual_review_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
