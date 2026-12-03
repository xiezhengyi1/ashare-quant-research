"""Reconcile full domestic sector ETF holdings and their disclosure dates."""

import csv
import json
import re
import subprocess
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .pm_earnings_weights_seed_v36 import PATTERN
from .pm_sector_fund_reports_v37 import FUNDS, OUT, VINTAGES
from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs


WRAPPED = re.compile(
    r"(?m)^[ \t]+([\d,]+\.\d?)[ \t]*\n"
    r"[ \t]*(\d{1,3})[ \t]+(\d{6})[ \t]+(.+?)[ \t]+([\d,]+)[ \t]+(\d+\.\d{2})[ \t]*\n"
    r"[ \t]+(\d{1,2})[ \t]*$"
)


def number(value):
    return Decimal(value.replace(",", ""))


def extract(pdf):
    text = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], encoding="utf-8")
    industry = list(re.finditer(r"(?m)^[78]\.2 +[^\n]*股票投资组合\s*$", text))[-1]
    n = industry[0][0]
    detail = list(re.finditer(rf"(?m)^{n}\.3 +[^\n]*股票[^\n]*明细\s*$", text))[-1].start()
    sector_summary = re.split(rf"(?m)^{n}\.2\.2\s", text[industry.end():detail], maxsplit=1)[0]
    (total, weight), = re.findall(r"(?m)^\s*合\s*计\s+([\d,]+\.\d{2})\s+(\d+\.\d{2})\s*$", sector_summary)
    block = re.split(rf"(?m)^{n}\.3\.2\s|^{n}\.4\s", text[detail:], maxsplit=1)[0]
    scope = "index_segment" if re.search(rf"(?m)^{n}\.3\.1\s", block) else "all_stock_holdings"
    meta = re.search(r"(?m)^\s*净资产合计\s+([\d,]+\.\d{2})", text)
    nav = number(meta[1])
    rows = [match.groups() for line in block.splitlines() if (match := PATTERN.fullmatch(line))]
    for prefix, rank, code, name, shares, percent, suffix in WRAPPED.findall(block):
        rows.append((rank, code, name, shares, prefix+suffix, percent))
    rows.sort(key=lambda row: int(row[0]))
    assert rows and [int(row[0]) for row in rows] == list(range(1, len(rows)+1))
    assert len({row[1] for row in rows}) == len(rows)
    values = [number(row[4]) for row in rows]
    assert sum(values) == number(total)
    assert abs(sum(values)/nav*100-Decimal(weight)) <= Decimal("0.005")
    assert all(abs(value/nav*100-Decimal(row[5])) <= Decimal("0.005") for row, value in zip(rows, values))
    return nav, weight, scope, list(zip(rows, values))


def main():
    reports_file = OUT/"reports.csv"
    reports = pd.read_csv(reports_file, keep_default_na=False)
    assert len(reports) == len(FUNDS)*len(VINTAGES) and not reports.duplicated(["fund", "vintage"]).any()
    reports = reports.loc[reports.status.eq("archived")]
    assert reports.disclosed_on.le(TRAIN_END).all()
    summary = []
    holdings_file = OUT/"reported_holdings.csv"
    with holdings_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fund", "vintage", "holdings_as_of", "disclosed_on", "first_signal", "scope", "security_code",
                         "security_name", "shares", "fair_value_cny", "fund_nav_weight", "source"])
        for row in reports.itertuples(index=False):
            pdf = OUT/row.file
            assert digest(pdf) == row.sha256
            nav, reported_weight, scope, lines = extract(pdf)
            for stock, value in lines:
                writer.writerow([row.fund, row.vintage, row.holdings_as_of, row.disclosed_on, row.first_signal, scope,
                                 stock[1], stock[2], stock[3].replace(",", ""), value, f"{value/nav:.12f}", row.source])
            summary.append(dict(fund=row.fund, vintage=row.vintage, holdings_as_of=row.holdings_as_of,
                                disclosed_on=row.disclosed_on, first_signal=row.first_signal,
                                first_possible_open=row.first_possible_open, stock_count=len(lines), scope=scope,
                                stock_value_cny=sum(v for _, v in lines), net_assets_cny=nav,
                                reported_weight_pct=reported_weight, source=row.source, raw_sha256=row.sha256))
            print(row.fund, row.vintage, len(lines), reported_weight, flush=True)

    snapshots = pd.DataFrame(summary)
    snapshots.to_csv(OUT/"snapshots.csv", index=False)
    bars, _, _ = inputs("train")
    mapped = []
    for fund, known in snapshots.groupby("fund"):
        available = known.sort_values("first_signal")
        signal = pd.to_datetime(available.first_signal).to_numpy()
        for fold, dates in FOLDS.items():
            for date, quote in bars["close"].loc[slice(*dates), fund].items():
                i = signal.searchsorted(date.to_datetime64(), side="right")-1
                if pd.notna(quote) and i >= 0:
                    use = available.iloc[i]
                    age = (date-pd.Timestamp(use.holdings_as_of)).days
                    mapped.append(dict(fold=fold, fund=fund, signal_date=str(date.date()),
                                       vintage=use.vintage, weight_age_days=age))
    daily = pd.DataFrame(mapped)
    daily.to_csv(OUT/"daily_available_reports.csv", index=False)
    coverage = daily.groupby(["fold", "fund"]).agg(sessions=("signal_date", "size"),
        min_weight_age=("weight_age_days", "min"), max_weight_age=("weight_age_days", "max"),
        reports=("vintage", "nunique")).reset_index()
    coverage.to_csv(OUT/"coverage_by_fold.csv", index=False)
    manifest = dict(archived_reports=len(reports), distinct_funds=snapshots.fund.nunique(),
                    holdings_rows=int(snapshots.stock_count.sum()), covered_fund_days=len(daily),
                    passed_through=TRAIN_END,
                    calendar_and_quotes_sha256=digest(ARCHIVE/"train_bars.csv"),
                    input_sha256={reports_file.name:digest(reports_file),
                                  **{row.file:row.sha256 for row in reports.itertuples()},
                                  **{p.relative_to(OUT).as_posix():digest(p) for p in
                                     sorted((OUT/"official_notices").glob("*/*.json"))}},
                    source_sha256={name:digest(Path(__file__).with_name(name)) for name in (
                        Path(__file__).name, "pm_sector_fund_reports_v37.py", "pm_earnings_weights_seed_v36.py")},
                    output_sha256={p.name:digest(p) for p in (holdings_file, OUT/"snapshots.csv",
                                          OUT/"daily_available_reports.csv", OUT/"coverage_by_fold.csv")})
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
