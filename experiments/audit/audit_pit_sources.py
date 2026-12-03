"""Independent offline audit of vendor history and the 2021 official boundary.

Run with qlib/.venv/Scripts/python.exe -X utf8 experiments/audit/audit_pit_sources.py.
Source agreement is not official effective-date acceptance.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantlab.core.io import Panel

DATA = ROOT / "data/qlib/cn_data_v2"
OUT = ROOT / "experiments/research_restart"
OFFICIAL_URL = "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20210528_5476672.shtml"


def audit():
    panel = Panel(DATA)
    calendar = panel.calendar
    scan = json.loads((ROOT / "tools/dataset/reports/bs_index_scan.json").read_text(encoding="utf-8"))
    masks = {}
    report = {"source_notice": OFFICIAL_URL, "official_effective_after_close": "2021-06-11",
              "first_trading_session_after_effective": "2021-06-15", "files": {}}
    for name, size in [("csi300", 300), ("csi500", 500), ("csi800", 800)]:
        path = DATA / "instruments" / f"{name}_pit.txt"
        intervals = pd.read_csv(path, sep="\t", header=None, names=["code", "start", "end"])
        codes = sorted(intervals.code.unique())
        mask = panel.instruments(f"{name}_pit").mask(calendar, codes)
        masks[name] = mask
        counts = mask.sum(axis=1)
        active = counts > 0
        bad_endpoints = int((~pd.to_datetime(intervals.start).isin(calendar)).sum()
                            + (~pd.to_datetime(intervals.end).isin(calendar)).sum())
        overlap = []
        for code, group in intervals.groupby("code"):
            ordered = group.sort_values("start")
            if (ordered.start.iloc[1:].to_numpy() <= ordered.end.iloc[:-1].to_numpy()).any():
                overlap.append(code)
        entry = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "symbols": len(codes), "intervals": len(intervals),
                 "coverage_start": str(calendar[active][0].date()),
                 "coverage_end": str(calendar[active][-1].date()),
                 "non_trading_endpoints": bad_endpoints, "overlapping_codes": overlap,
                 "unexpected_count_days": {str(d.date()): int(n) for d, n in counts[active & (counts != size)].items()}}
        if name != "csi800":
            mismatches = []
            compared = 0
            for row in scan["indexes"][name]["records"]:
                if not row["codes"]:
                    continue
                date = pd.Timestamp(row["date"])
                actual = set(mask.columns[mask.loc[date]])
                expected = set(row["codes"])
                compared += 1
                if actual != expected:
                    mismatches.append({"date": row["date"], "only_file": sorted(actual - expected),
                                       "only_cached_source": sorted(expected - actual)})
            entry["cached_source_comparisons"] = compared
            entry["cached_source_mismatches"] = mismatches
        report["files"][name] = entry
    codes = sorted(set(masks["csi800"].columns) | set(masks["csi300"].columns) | set(masks["csi500"].columns))
    union = masks["csi300"].reindex(columns=codes, fill_value=False) | masks["csi500"].reindex(columns=codes, fill_value=False)
    report["csi800_union_mismatched_cells"] = int((union != masks["csi800"].reindex(columns=codes, fill_value=False)).to_numpy().sum())
    # This source table covers only four named changes, not the complete event.
    events = pd.read_csv(OUT / "pit_events_official.csv")
    expected = dict(zip(events.instrument, events.action == "add"))
    report["official_event_rows_verified"] = len(events)
    report["complete_official_event_accepted"] = False
    report["official_event_table_sha256"] = hashlib.sha256((OUT / "pit_events_official.csv").read_bytes()).hexdigest()
    report["official_before_effective_checks"] = {}
    for date in ["2021-05-28", "2021-06-11"]:
        day = masks["csi300"].loc[date]
        old = {code: not member for code, member in expected.items()}
        actual = {code: bool(day[code]) for code in expected}
        report["official_before_effective_checks"][date] = {"expected": old, "actual": actual, "matches": actual == old}
    official_checks = {}
    for date in ["2021-06-15", "2021-06-30", "2021-07-19"]:
        day = masks["csi300"].loc[date]
        actual = {code: bool(day[code]) for code in expected}
        official_checks[date] = {"expected": expected, "actual": actual, "matches": actual == expected}
    report["official_named_changes"] = official_checks
    report["official_date_acceptance"] = "NOT_ACCEPTED" if not official_checks["2021-06-15"]["matches"] else "NAMED_CHANGES_ONLY"
    report["limitation"] = "Cached vendor-source agreement does not verify official dates, full constituents, or absence of intraweek changes. csi800 has incomplete coverage before csi500 starts."
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pit_source_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"official_date_acceptance": report["official_date_acceptance"],
                      "official_named_changes": official_checks,
                      "cached_source_mismatch_counts": {n: len(v["cached_source_mismatches"]) for n, v in report["files"].items() if "cached_source_mismatches" in v}}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    audit()
