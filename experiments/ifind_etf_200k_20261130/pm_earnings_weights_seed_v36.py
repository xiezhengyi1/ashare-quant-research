"""Reconcile a published ETF holdings snapshot before using it for research."""

import csv
import json
import re
import subprocess
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .stability import TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs


OUT = ARCHIVE.parent / "earnings_weight_probe_v36"
SOURCE = "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-08-30/510500_20250830_XOCN.pdf"
AS_OF = "2025-06-30"
PUBLISHED = "2025-08-30"
PATTERN = re.compile(r"^\s*(\d{1,3})\s+(\d{6})\s+(.+?)\s+([\d,]+)\s+([\d,]+\.\d{2})\s+(\d+\.\d{2})\s*$")


def main():
    pdf = OUT/"510500_2025H1.pdf"
    text = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], encoding="utf-8")
    cover = text.split("\f", 1)[0].replace(" ", "")
    assert "2025年06月30日" in cover and "送出日期：2025年8月30日" in cover
    body = text.split("7.2.1 期末指数投资按行业分类的境内股票投资组合", 1)[1].split("7.2.2 期末积极投资", 1)[0]
    subtotal, percent = re.search(r"合计\s+([\d,]+\.\d{2})\s+(\d+\.\d{2})", body).groups()
    nav = Decimal(re.search(r"^净资产合计\s+([\d,]+\.\d{2})", text, re.MULTILINE)[1].replace(",", ""))
    body = text.split("7.3.1 报告期末指数投资", 1)[1].split("7.3.2 期末积极投资", 1)[0]
    lines = [match.groups() for line in body.splitlines() if (match := PATTERN.fullmatch(line))]
    assert [int(row[0]) for row in lines] == list(range(1, 501))
    assert len({row[1] for row in lines}) == 500
    values = [Decimal(row[4].replace(",", "")) for row in lines]
    assert sum(values) == Decimal(subtotal.replace(",", ""))
    assert abs(sum(values)/nav*100-Decimal(percent)) <= Decimal("0.005")
    assert all(abs(value/nav*100-Decimal(row[5])) <= Decimal("0.005") for value, row in zip(values, lines))

    sessions = inputs("train")[0].index
    disclosure = pd.Timestamp(PUBLISHED)
    idx = sessions.searchsorted(disclosure, side="right")
    first_signal, first_fill = sessions[idx:idx+2].strftime("%Y-%m-%d")
    root = Path(__file__).resolve().parents[2]
    membership = root/"data/qlib/cn_data_v2/instruments/csi500_pit.txt"
    ranges = pd.read_csv(membership, sep="\t", header=None, names=["code", "start", "end"], dtype=str)
    ranges = ranges.loc[ranges.start.le(TRAIN_END)].copy()
    ranges["end"] = ranges.end.where(ranges.end.le(TRAIN_END), TRAIN_END)
    report_names = {row[1] for row in lines}
    intersection = {}
    for date in (AS_OF, first_signal):
        index_names = set(ranges.loc[ranges.start.le(date) & ranges.end.ge(date), "code"].str[-6:])
        intersection[date] = dict(local_members=len(index_names), in_both=len(index_names & report_names))

    table = OUT/"reported_index_stock_holdings.csv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(["security_code", "security_name", "shares", "fair_value_cny", "reported_nav_percent",
                             "nav_weight", "holdings_as_of", "disclosed_on", "usable_signal_date"])
        for row, value in zip(lines, values):
            csv_writer.writerow([row[1], row[2], row[3].replace(",", ""), value, row[5],
                                 f"{value/nav:.12f}", AS_OF, PUBLISHED, first_signal])

    manifest = dict(fund="510500.SH", source=SOURCE, holdings_as_of=AS_OF, disclosed_on=PUBLISHED,
                    first_signal=first_signal, first_possible_open=first_fill, reported_stock_count=500,
                    fund_nav_cny=str(nav), index_stock_value_cny=str(sum(values)),
                    reported_percent_of_fund_nav=percent, local_index_overlap=intersection,
                    raw_pdf_sha256=digest(pdf), output_sha256=digest(table), code_sha256=digest(Path(__file__)),
                    reference_membership_sha256=digest(membership))
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
