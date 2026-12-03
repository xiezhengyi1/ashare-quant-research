"""Discover publication-dated historical ETF report PDFs."""

import argparse
import csv
import json
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .stability import TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs
from .stability_notice_train import dated_notices


OUT = ARCHIVE.parent / "earnings_holdings_v37"
FUNDS = ("510300.SH", "510500.SH")
PERIODS = ("2023年年度报告", "2024年中期报告", "2024年年度报告", "2025年中期报告")
LABELS = dict(zip(PERIODS, ("2023A", "2024H1", "2024A", "2025H1")))
AS_OF = {"2023A": "2023-12-31", "2024H1": "2024-06-30",
         "2024A": "2024-12-31", "2025H1": "2025-06-30"}
ROW = re.compile(r"^\s*(\d{1,3})\s+(\d{6})\s+(.+?)\s+([\d,]+)\s+"
                 r"(?:([\d,]+\.\d{0,2})\s+)?(\d+\.\d{2})\s*$")


def discover():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for fund in FUNDS:
        for number, title in enumerate(PERIODS):
            folder = OUT/"notices"/f"{fund}_{number}"
            folder.mkdir(parents=True, exist_ok=True)
            found = dated_notices(fund, "2024-01-01", "2025-12-31", archive=folder, title=title)
            for notice in found:
                assert notice["SECURITY_CODE"] == fund[:6]
                records.append(dict(fund=fund, query=title, date=notice["SSEDATE"],
                                    title=notice["TITLE"], url="https://www.sse.com.cn"+notice["URL"]))
            print(fund, title, len(found), flush=True)
    (OUT/"discovery.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2), flush=True)


def fetch_report(record):
    assert "2024-01-01" <= record["date"] <= "2025-12-31"
    assert f"/{record['date']}/" in record["url"]
    assert record["url"].endswith(".pdf") and record["fund"][:6] in record["url"]
    target = OUT/f"{record['fund'][:6]}_{LABELS[record['query']]}.pdf"
    if record["fund"] == "510500.SH" and LABELS[record["query"]] == "2025H1":
        shutil.copyfile(ARCHIVE.parent/"earnings_weight_probe_v36/510500_2025H1.pdf", target)
    else:
        subprocess.run(["curl.exe", "-fsSL", "--max-time", "60", "-A", "Mozilla/5.0",
                        "-e", "https://www.sse.com.cn/", record["url"], "-o", str(target)], check=True)
    with target.open("rb") as handle:
        assert handle.read(5) == b"%PDF-"
    return dict(**record, file=target.name, sha256=digest(target), bytes=target.stat().st_size)


def fetch():
    records = json.loads((OUT/"discovery.json").read_text(encoding="utf-8"))
    assert len(records) == len(FUNDS)*len(PERIODS)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(fetch_report, records))
    (OUT/"sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in result:
        print(row["file"], row["date"], row["bytes"], row["sha256"], flush=True)


def section(text, start, end):
    first = re.search(r"(?m)^[ \t]*"+start+r"\s+[^\n]*", text)
    last = re.search(r"(?m)^[ \t]*"+end+r"(?:\s|\.)", text[first.end():])
    return text[first.start():first.end()+last.start()]


def holding_rows(body):
    lines = body.splitlines()
    records = []
    for i, line in enumerate(lines):
        match = ROW.fullmatch(line)
        if not match:
            continue
        number, code, name, quantity, value, percent = match.groups()
        if value is None:
            value = lines[i-1].strip()+lines[i+1].strip()
        elif len(value.split(".")[1]) < 2:
            value += next(x.strip() for x in lines[i+1:] if re.fullmatch(r"\d{1,2}", x.strip()))
        assert re.fullmatch(r"[\d,]+\.\d{2}", value)
        records.append(dict(number=int(number), code=code, name=name, shares=int(quantity.replace(",", "")),
                            value=Decimal(value.replace(",", "")), percent=Decimal(percent)))
    assert [r["number"] for r in records] == list(range(1, len(records)+1))
    assert len({r["code"] for r in records}) == len(records)
    return records


def industry_total(body):
    matches = re.findall(r"合计\s+([\d,]+\.\d{2})\s+(\d+\.\d{2})", body)
    assert len(matches) == 1
    value, percent = matches[0]
    return Decimal(value.replace(",", "")), Decimal(percent)


def security_exchange(code):
    if code.startswith(("6", "9")):
        return "SH"
    if code.startswith(("0", "2", "3")):
        return "SZ"
    return "OTHER"


def local_members(fund, day):
    index = "csi300" if fund == "510300.SH" else "csi500"
    path = Path("data/qlib/cn_data_v2/instruments")/f"{index}_pit.txt"
    members = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            code, start, end = line.rstrip().split("\t")
            if start <= TRAIN_END:
                end = min(end, TRAIN_END)
                if start <= day <= end:
                    members.add(code[-6:])
    return members


def parse_report(record, sessions):
    pdf = OUT/record["file"]
    assert digest(pdf) == record["sha256"]
    dest = pdf.with_suffix(".txt")
    subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(dest)], check=True)
    text = dest.read_text(encoding="utf-8")
    cover = "".join(text.split("\f", 1)[0].split())
    label = pdf.stem.split("_")[1]
    as_of = AS_OF[label]
    year, month, day = map(int, as_of.split("-"))
    assert re.search(rf"{year}年0?{month}月0?{day}日", cover)
    year, month, day = map(int, record["date"].split("-"))
    assert re.search(rf"送出日期[：:]{year}年0?{month}月0?{day}日", cover)
    chapter = "8" if label.endswith("A") else "7"
    hong_kong = section(text, chapter+r"\.2\.3", chapter+r"\.3")
    assert "未持有港股通投资股票" in "".join(hong_kong.split()) or re.search(r"(?m)^\s*无。", hong_kong)
    index_rows = holding_rows(section(text, chapter+r"\.3\.1", chapter+r"\.3\.2"))
    active_rows = holding_rows(section(text, chapter+r"\.3\.2", chapter+r"\.4"))
    expected = 300 if record["fund"] == "510300.SH" else 500
    assert len(index_rows) == expected
    assert not ({r["code"] for r in index_rows} & {r["code"] for r in active_rows})
    nav_match = re.search(r"^\s*净资产合计\s+([\d,]+\.\d{2})", text, re.MULTILINE)
    nav = Decimal(nav_match[1].replace(",", ""))
    totals = {}
    for kind, rows, start, end in (("index", index_rows, "2.1", "2.2"),
                                    ("active", active_rows, "2.2", "3")):
        expected_value, expected_percent = industry_total(section(
            text, chapter+r"\."+start.replace(".", r"\."), chapter+r"\."+end.replace(".", r"\.")))
        total = sum(row["value"] for row in rows)
        assert total == expected_value
        assert abs(total/nav*100-expected_percent) <= Decimal("0.005")
        assert all(abs(row["value"]/nav*100-row["percent"]) <= Decimal("0.005") for row in rows)
        counts = Counter(security_exchange(row["code"]) for row in rows)
        totals[kind] = dict(count=len(rows), value_cny=str(total), reported_nav_percent=str(expected_percent),
                            exchange_counts={key: counts[key] for key in ("SH", "SZ", "OTHER")})
    headings = list(re.finditer(rf"(?m)^[ \t]*{chapter}\.1\s+[^\n]*资产组合", text))
    end = re.search(rf"(?m)^[ \t]*{chapter}\.2\s+", text[headings[-1].end():])
    allocation = text[headings[-1].start():headings[-1].end()+end.start()]
    stock_total = Decimal(re.search(r"其中\s*：\s*股票\s+([\d,]+\.\d{2})", allocation)[1].replace(",", ""))
    table_total = sum(row["value"] for row in index_rows+active_rows)
    adjustment = stock_total-table_total
    assert adjustment == 0 or "可退替代款估值增值" in "".join(allocation.split())
    idx = sessions.searchsorted(pd.Timestamp(record["date"]), side="right")
    first_signal, first_open = sessions[idx:idx+2].strftime("%Y-%m-%d")
    report_codes = {row["code"] for row in index_rows}
    comparison_dates = {"first_signal": first_signal}
    if as_of >= "2024-01-01":
        comparison_dates["holdings_as_of_last_session"] = sessions[sessions.searchsorted(pd.Timestamp(as_of), side="right")-1].strftime("%Y-%m-%d")
    overlap = {}
    for key, when in comparison_dates.items():
        members = local_members(record["fund"], when)
        overlap[key] = dict(date=when, local_count=len(members), matching_count=len(members & report_codes))
    rows = []
    for kind, group in (("index", index_rows), ("active", active_rows)):
        for row in group:
            exchange = security_exchange(row["code"])
            rows.append(dict(fund=record["fund"], period=label, holdings_as_of=as_of,
                             disclosed_on=record["date"], usable_signal_date=first_signal,
                             first_open=first_open, group=kind, security_code=row["code"],
                             exchange=exchange, security_name=row["name"], shares=row["shares"],
                             fair_value_cny=str(row["value"]), reported_nav_percent=str(row["percent"]),
                             nav_weight=f"{row['value']/nav:.12f}"))
    result = dict(fund=record["fund"], period=label, as_of=as_of, disclosure=record["date"],
                  first_signal=first_signal, first_open=first_open, nav_cny=str(nav),
                  groups=totals, hong_kong_connect_stocks="none", combined_holdings_value_cny=str(table_total),
                  asset_allocation_stock_cny=str(stock_total), refundable_substitution_adjustment_cny=str(adjustment),
                  local_membership_overlap=overlap, source_url=record["url"], pdf=pdf.name,
                  pdf_sha256=record["sha256"], extracted_text_sha256=digest(dest))
    return result, rows


def parse():
    records = json.loads((OUT/"sources.json").read_text(encoding="utf-8"))
    sessions = inputs("train")[0].index
    results, rows = [], []
    for record in records:
        result, holdings = parse_report(record, sessions)
        results.append(result)
        rows.extend(holdings)
        print(result["fund"], result["period"], result["first_signal"], result["first_open"],
              result["groups"], "allocation_adjustment", result["refundable_substitution_adjustment_cny"], flush=True)
    target = OUT/"training_reported_stock_holdings.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(snapshots=results, holdings_count=len(rows), holdings_csv_sha256=digest(target),
                    sources_sha256=digest(OUT/"sources.json"), parser_sha256=digest(Path(__file__)),
                    note="Fund NAV weights at reporting date, not daily index constituent weights.")
    (OUT/"holdings_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("discover", "fetch", "parse"))
    {"discover": discover, "fetch": fetch, "parse": parse}[parser.parse_args().stage]()
