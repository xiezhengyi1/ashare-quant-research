"""Compare the official archive with the bridged provider, reporting aggregates only."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import hashlib
import json
import struct
import tarfile

import numpy as np
import pandas as pd

AUDIT = Path(__file__).resolve().parent
RELEASE = AUDIT / "investment_data_2026-11-30"
ARCHIVE = RELEASE / "qlib_bin.verified.tar.gz"
TARGET = AUDIT / "test_csi800_2025_20261130_dolt"
calendar = (RELEASE / "metadata/calendars/day.txt").read_text(encoding="utf-8").splitlines()
days = (TARGET / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
start = bisect_left(calendar, days[0])
stop = bisect_right(calendar, days[-1])
assert calendar[start:stop] == days
symbols = sorted({line.split("\t")[0] for line in (TARGET / "instruments/csi800_pit.txt").read_text().splitlines()})
index = {code.lower(): i for i, code in enumerate(symbols)}
fields = ("open", "high", "low", "close", "volume", "vwap", "factor", "amount")
field_index = {field: i for i, field in enumerate(fields)}
old = np.full((len(days), len(symbols), len(fields)), np.nan, dtype=np.float64)
official = np.full_like(old, np.nan)
for code, j in index.items():
    for field, k in field_index.items():
        data = (TARGET / "features" / code / f"{field}.day.bin").read_bytes()
        first = int(struct.unpack("<f", data[:4])[0])
        values = np.frombuffer(data[4:], dtype="<f4")
        old[first:first + len(values), j, k] = values

seen = set()
with tarfile.open(ARCHIVE, mode="r|gz") as archive:
    for item in archive:
        parts = item.name.split("/")
        if len(parts) != 4 or parts[1] != "features" or parts[2] not in index:
            continue
        field = parts[3].split(".")[0]
        if field not in field_index or parts[3] != f"{field}.day.bin":
            continue
        handle = archive.extractfile(item)
        source_first = int(struct.unpack("<f", handle.read(4))[0])
        first = max(start, source_first)
        end = min(stop, source_first + item.size // 4 - 1)
        assert first < end
        handle.read(4 * (first - source_first))
        data = handle.read(4 * (end - first))
        assert len(data) == 4 * (end - first)
        official[first - start:end - start, index[parts[2]], field_index[field]] = np.frombuffer(data, dtype="<f4")
        seen.add((parts[2], field))
assert len(seen) == len(symbols) * len(fields)

active = np.zeros((len(days), len(symbols)), dtype=bool)
for line in (TARGET / "instruments/csi800_pit.txt").read_text().splitlines():
    code, first, end = line.split("\t")
    active[bisect_left(days, first):bisect_right(days, end), index[code.lower()]] = True
assert np.all(active.sum(axis=1) == 800)


def metric(a, b, rows):
    a, b = a[rows], b[rows]
    valid_a, valid_b = np.isfinite(a), np.isfinite(b)
    comparable = valid_a & valid_b & (np.abs(b) > 1e-15)
    error = np.abs(a[comparable] / b[comparable] - 1)
    assert len(error) > 0
    return {"comparable": len(error), "only_bridged_finite": int((valid_a & ~valid_b).sum()),
            "only_archive_finite": int((~valid_a & valid_b).sum()),
            "median_relative_error": float(np.median(error)), "p99_relative_error": float(np.quantile(error, .99)),
            "max_relative_error": float(np.max(error)), "over_1e-5": int((error > 1e-5).sum()),
            "over_1e-3": int((error > 1e-3).sum())}


periods = {"2025": np.array([d.startswith("2025-") for d in days]),
           "2026_pre_tail": np.array(["2026-01-01" <= d <= "2026-09-29" for d in days]),
           "2026_tail": np.array(["2026-09-30" <= d <= "2026-11-30" for d in days])}
oc, of, oa = (old[:, :, field_index[x]] for x in ("close", "factor", "amount"))
nc, nf, na = (official[:, :, field_index[x]] for x in ("close", "factor", "amount"))
with np.errstate(invalid="ignore", divide="ignore"):
    old_raw, new_raw = oc / of, nc / nf
report_periods = {}
with np.errstate(invalid="ignore", divide="ignore"):
    for name, rows in periods.items():
        values = {"raw_close": metric(old_raw, new_raw, rows), "amount": metric(oa, na, rows)}
        for field in ("open", "high", "low", "vwap"):
            values[f"raw_{field}"] = metric(old[:, :, field_index[field]] / of,
                                             official[:, :, field_index[field]] / nf, rows)
        values["raw_volume"] = metric(old[:, :, field_index["volume"]] * of,
                                      official[:, :, field_index["volume"]] * nf, rows)
        report_periods[name] = values

scale_drifts = []
scale_count = 0
different_scale_codes = []
within_stock_scale_changes = []
train_rows = periods["2025"]
for j in range(len(symbols)):
    a, b = oc[train_rows, j], nc[train_rows, j]
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if ok.any():
        ratio = a[ok] / b[ok]
        median = np.median(ratio)
        scale_drifts.append(float(np.max(np.abs(ratio / median - 1))))
        scale_count += int(abs(median - 1) > 1e-5)
        if abs(median - 1) > 1e-5:
            different_scale_codes.append(symbols[j])
        if scale_drifts[-1] > 1e-5:
            within_stock_scale_changes.append(symbols[j])

boundary_rows = np.array(["2026-09-29" <= d <= "2026-11-30" for d in days])
boundary_scale_drifts = []
for j in range(len(symbols)):
    a, b = oc[boundary_rows, j], nc[boundary_rows, j]
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if ok.sum() >= 2:
        ratio = a[ok] / b[ok]
        median = np.median(ratio)
        boundary_scale_drifts.append(float(np.max(np.abs(ratio / median - 1))))

rank_comparisons = {}
with np.errstate(invalid="ignore", divide="ignore"):
    for period, first, last in (("pre_tail", "2026-01-01", "2026-09-29"),
                                ("tail", "2026-09-30", "2026-11-30")):
        rank_errors = []
        rank_dates = 0
        finite_unequal = 0
        changed_days = {10: 0, 12: 0}
        most_changed = {10: 0, 12: 0}
        cross_boundary_windows = 0
        for i, day in enumerate(days):
            if i < 60 or not first <= day <= last:
                continue
            left = oc[i] / oc[i - 60] - 1
            right = nc[i] / nc[i - 60] - 1
            lvalid = np.isfinite(left) & active[i]
            rvalid = np.isfinite(right) & active[i]
            finite_unequal += int((lvalid ^ rvalid).sum())
            valid = lvalid & rvalid
            if valid.any():
                lv, rv = left[valid], right[valid]
                lrank = pd.Series(lv).rank(method="average", pct=True).to_numpy()
                rrank = pd.Series(rv).rank(method="average", pct=True).to_numpy()
                rank_errors.extend(np.abs(lrank - rrank).tolist())
                for n in (10, 12):
                    ltop = set(np.argsort(-lv, kind="stable")[:n])
                    rtop = set(np.argsort(-rv, kind="stable")[:n])
                    replacements = len(ltop - rtop)
                    changed_days[n] += int(replacements > 0)
                    most_changed[n] = max(most_changed[n], replacements)
                rank_dates += 1
                cross_boundary_windows += int(days[i - 60] <= "2026-09-29" < day)
        errors = np.array(rank_errors)
        assert len(errors) > 0
        rank_comparisons[period] = {
            "dates": rank_dates, "comparable_member_days": len(errors),
            "unequal_finite_member_days": finite_unequal, "windows_crossing_2026_09_29": cross_boundary_windows,
            "p99_absolute_rank_difference": float(np.quantile(errors, .99)),
            "max_absolute_rank_difference": float(np.max(errors)),
            "count_rank_difference_over_0_01": int((errors > .01).sum()),
            "top10_days_with_different_members": changed_days[10],
            "top10_max_replaced_members": most_changed[10],
            "top12_days_with_different_members": changed_days[12],
            "top12_max_replaced_members": most_changed[12],
        }
result = {
    "official_archive_sha256": "7f67362c5f0bd6a23749107d622807516952f27ad575dca76e2635f49ea1bb7b",
    "target_provider": str(TARGET), "symbols": len(symbols), "field_files": len(seen),
    "period_comparisons_all_selected_symbols": report_periods,
    "2025_adjusted_close_scale": {"symbols_with_comparable_values": len(scale_drifts),
                                  "symbols_with_median_scale_different_from_1_by_1e-5": scale_count,
                                  "different_scale_codes": different_scale_codes,
                                  "within_stock_scale_change_codes": within_stock_scale_changes,
                                  "p99_within_symbol_relative_drift": float(np.quantile(scale_drifts, .99)),
                                  "max_within_symbol_relative_drift": max(scale_drifts)},
    "boundary_and_tail_adjusted_scale": {"comparable_symbols": len(boundary_scale_drifts),
                                         "p99_within_stock_relative_drift": float(np.quantile(boundary_scale_drifts, .99)),
                                         "max_within_stock_relative_drift": max(boundary_scale_drifts),
                                         "symbols_above_1e-5": int((np.array(boundary_scale_drifts) > 1e-5).sum())},
    "cross_sectional_60_day_momentum_pct_rank_2026": rank_comparisons,
    "individual_test_prices_or_returns_reported": False,
    "source_relationship": "Same vendor, distinct source snapshots; this is not an independent market-data validation.",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(AUDIT / "release_vs_dolt_provider_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
