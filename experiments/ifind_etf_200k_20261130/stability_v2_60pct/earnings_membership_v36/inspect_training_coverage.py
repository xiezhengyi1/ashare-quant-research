"""Measure 2024–2025 index-membership and stock-close coverage."""

import json
import struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.ifind_etf_200k_20261130.stability import FOLDS, digest
from experiments.ifind_etf_200k_20261130.stability_new_listings_v12 import inputs


OUT = Path(__file__).resolve().parent
QLIB = Path("data/qlib/cn_data_v2")
WEIGHTS = Path("research/_probe/csi300_weight.zip")
INDEXES = ("csi300", "csi500", "csi800")
START, END = "2024-01-01", "2025-12-31"


def intervals(path):
    result = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            code, start, end = line.rstrip().split("\t")
            if start <= END:
                end = min(end, END)
                if end >= START:
                    result.append((code, max(start, START), end))
    return result


def membership(intervals_, day):
    return {code for code, start, end in intervals_ if start <= day <= end}


def main():
    bars, _, _ = inputs("train")
    dates = bars.index.strftime("%Y-%m-%d").tolist()
    with (QLIB/"calendars/day.txt").open(encoding="utf-8") as handle:
        calendar = []
        for line in handle:
            calendar.append(line.strip())
            if calendar[-1] == END:
                break
    assert [day for day in calendar if day >= START] == dates
    calendar_index = {day: i for i, day in enumerate(calendar)}
    months = bars.index.to_series().groupby(bars.index.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()
    stocks = {name: intervals(QLIB/f"instruments/{name}_pit.txt") for name in INDEXES}
    available = intervals(QLIB/"instruments/all.txt")
    universe = set().union(*(membership(items, day) for items in stocks.values() for day in months))
    valid_prices = {}
    for code in universe:
        path = QLIB/"features"/code.lower()/"close.day.bin"
        if path.is_file():
            with path.open("rb") as handle:
                offset = int(struct.unpack("<f", handle.read(4))[0])
                values = np.frombuffer(handle.read(max(0, len(calendar)-offset)*4), dtype="<f4")
            valid_prices[code] = {day for day in months if 0 <= calendar_index[day]-offset < len(values)
                                  and np.isfinite(values[calendar_index[day]-offset])
                                  and values[calendar_index[day]-offset] > 0}
    rows = []
    for day in months:
        sets = {name: membership(stocks[name], day) for name in INDEXES}
        assert sets["csi800"] == sets["csi300"] | sets["csi500"]
        listed = membership(available, day)
        for name, constituents in sets.items():
            rows.append(dict(month_end=day, index=name, constituents=len(constituents),
                             in_all_instruments=len(constituents & listed),
                             finite_positive_close=sum(day in valid_prices.get(c, set()) for c in constituents)))
    monthly = pd.DataFrame(rows)
    monthly.to_csv(OUT/"training_monthly_coverage.csv", index=False)
    switches = []
    for name, records in stocks.items():
        before = membership(records, dates[0])
        for day in dates[1:]:
            current = membership(records, day)
            if current != before:
                switches.append(dict(index=name, date=day, added=len(current-before), removed=len(before-current)))
            before = current
    pd.DataFrame(switches).to_csv(OUT/"training_membership_changes.csv", index=False)
    known_starts = {}
    with (QLIB/"instruments/all.txt").open(encoding="utf-8") as handle:
        for line in handle:
            code, start, _ = line.rstrip().split("\t")
            if start <= END and (code not in known_starts or start < known_starts[code]):
                known_starts[code] = start
    end_indices, shifts = [], []
    with ZipFile(WEIGHTS) as archive:
        for name in archive.namelist():
            with archive.open(name) as handle:
                raw_start = int(struct.unpack("<f", handle.read(4))[0])
            end_indices.append(raw_start+(archive.getinfo(name).file_size-4)//4-1)
            code = name.split("/")[1].upper()
            start = known_starts.get(code, "")
            if start in calendar_index and start >= "2005-01-04":
                shifts.append(calendar_index[start]-raw_start)
    shift_counts = Counter(shifts)
    shift, matches = shift_counts.most_common(1)[0]
    etfs = {}
    for code in ("510300.SH", "510500.SH", "515800.SH"):
        if code in bars["close"]:
            etfs[code] = dict(in_universe=True, valid_2024=int(bars["close"].loc["2024", code].notna().sum()),
                              valid_2025=int(bars["close"].loc["2025", code].notna().sum()))
        else:
            etfs[code] = dict(in_universe=False)
    fold_months = [day for day in months if any(a <= day <= b for a, b in FOLDS.values())]
    report = dict(training_dates=len(dates), training_months=len(months), fold_months=len(fold_months),
                  monthly_summary={name: dict(months=len(group), constituents_min=int(group.constituents.min()),
                                              constituents_max=int(group.constituents.max()),
                                              price_min=int(group.finite_positive_close.min()),
                                              price_max=int(group.finite_positive_close.max()),
                                              stock_months=int(group.constituents.sum()),
                                              valid_close_stock_months=int(group.finite_positive_close.sum()))
                                   for name, group in monthly.groupby("index")},
                  weights=dict(series=len(end_indices), max_end_index=max(end_indices),
                               inferred_calendar_shift=shift, matching_start_offsets=matches,
                               compared_start_offsets=len(shifts), inferred_last_date=calendar[max(end_indices)+shift],
                               original_calendar_present=Path("research/_probe/qlib_data_cn_1d_latest.zip").exists()),
                  etfs=etfs,
                  source_hashes={str(path): digest(path) for path in
                                 [*(QLIB/f"instruments/{name}_pit.txt" for name in INDEXES), WEIGHTS,
                                  Path(__file__).resolve()]},
                  notes=["csi800 is the reconstructed union of csi300 and csi500, not an independently sourced file",
                         "stock closes are finite positive values only, not point-in-time earnings observations",
                         "weight calendar shift is inferred from overlapping stock start dates; original calendar is absent"])
    (OUT/"training_coverage_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("monthly", monthly.to_string(index=False), flush=True)
    print("membership changes", pd.DataFrame(switches).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
