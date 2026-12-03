"""Evidence and semantic checks for the 2024 official-document parser."""

import hashlib
import json
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.ifind_etf_200k_20261130 import pm_parse_disclosed_earnings_v39 as parser


HERE = Path(__file__).resolve().parent


def main():
    cases = (("归属于上市公司股东的净利润同比变动-10%至30%", "up", 10.),
             ("归属于上市公司股东的净利润同比变动-30%至10%", "down", -10.),
             ("归属于上市公司股东的净利润同比变动-10%至10%", "flat", 0.),
             ("归属于母公司所有者的净利润亏损幅度同比减少68.22%到78.81%", "up", 73.515),
             ("归属于母公司所有者的净利润同比减亏约49.73%", "up", 49.73))
    for raw, direction, value in cases:
        text, offsets = parser.compact(raw)
        result = parser.yoy_direction(raw, text, offsets)
        assert result["direction"] == direction and abs(result["metric_value"]-value) < 1e-8
    for raw in ("归属于母公司所有者的净利润约为-6.84亿元。3、公司预计EBITDA同比增长92.67%",
                "归属于母公司所有者的净利润10万元。扣除非经常性损益的净利润同比增长90%"):
        text, offsets = parser.compact(raw)
        assert parser.yoy_direction(raw, text, offsets) is None
    table = "项目 本报告期 上年同期\n归属于上市公司股东的净利润   50  100  -50%"
    checked = parser.flash_amount(table)
    assert (checked["direction"], checked["current_amount"], checked["previous_amount"]) == ("down", 50., 100.)
    conflict = parser.flash_amount(table.replace("-50%", "50%"))
    assert conflict["direction"] == "unknown" and conflict["unknown_reason"] == "amount_yoy_conflict"
    cross = "项目 本报告期 上年同期\n归属于上市公司股东的净利润 亏损：100万元至盈利：300万元 盈利：50万元"
    checked = parser.forecast_amount(cross)
    assert (checked["direction"], checked["current_amount"], checked["previous_amount"]) == ("up", 1000000., 500000.)
    assert parser.period("2025年一季度业绩预告", "2025年一季度业绩预告") == "2025Q1"
    template = dict(announcement_id="synthetic", code="000001", kind="forecast", title="test",
                    publication_date="2025-12-29", signal_date="2025-12-30", first_open="2025-12-31")
    invalid = (("publication_date", "2026-01-01"), ("signal_date", "2026-01-01"),
               ("first_open", "2026-01-01"), ("signal_date", "2025-12-29"))
    with TemporaryDirectory(dir=HERE) as directory:
        folder = Path(directory)
        for field, value in invalid:
            source = folder / f"{field}_{value}.csv"
            row = {**template, field: value}
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            try:
                parser.main(source, folder/"nonexistent_documents", folder/"output")
            except AssertionError:
                pass
            else:
                raise AssertionError((field, value))
    frame = pd.read_csv(HERE/"official_direction.csv", dtype=str, keep_default_na=False).set_index("announcement_id")
    expected = {"1220616002": "down", "1220614951": "up", "1220614807": "down",
                "1220615704": "down", "1220753448": "up", "1221378030": "up",
                "1220804863": "unknown", "1220927394": "down", "1220927968": "down"}
    for item, direction in expected.items():
        assert frame.at[item, "direction"] == direction
    assert frame.at["1220804863", "unknown_reason"] == "third_party_subject"
    assert frame.at["1220927394", "event_role"] == "superseded_same_day"
    assert frame.at["1220927968", "event_role"] == "corrected_same_day_event"
    assert "人民币元" in "".join(frame.at["1220927394", "header_evidence"].split())
    assert "人民币千元" in "".join(frame.at["1220927968", "header_evidence"].split())
    for item, row in frame.iterrows():
        raw = (parser.DOCUMENTS / f"{item}.txt").read_text(encoding="utf-8")
        for name in ("evidence_text", "current_evidence", "previous_evidence", "conflicting_evidence", "header_evidence"):
            if name in frame and row[name]:
                assert row[name] in raw, (item, name)
    initial_sha = hashlib.sha256((HERE/"official_direction_initial.csv").read_bytes()).hexdigest()
    assert initial_sha == "4d8b2fdaf4a7d032c634b8eb84c07639ed4731cc21523db2cb4407463e641104"
    result = dict(synthetic_cases=len(cases), unrelated_metric_cases=2, amount_order=True, amount_yoy_conflict=True,
                  cross_zero_amount=True, period_2025_q1=True, temporal_rejection_before_pdf=len(invalid),
                  known_official_documents=len(expected),
                  source_fragment_substrings_checked=len(frame), initial_artifact_sha256=initial_sha,
                  subject_and_correction=True)
    (HERE/"regression_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
