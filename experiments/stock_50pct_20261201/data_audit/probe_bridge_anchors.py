"""Find same-symbol, same-day scale anchors without revealing test prices."""

from bisect import bisect_left
from pathlib import Path
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/qlib/cn_data_v2"
calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
symbols = sorted({line.split("\t")[0] for line in (AUDIT / "extended_membership_20261130/csi800_pit.txt").read_text().splitlines()})
dates = ("2026-09-29", "2026-09-28", "2026-09-18", "2026-09-11", "2026-08-28", "2026-07-31")
rows = {}
for day in dates:
    x = json.loads((AUDIT / "marketwide_eod_tail" / f"{day}.json").read_bytes())
    assert x["date"] == day
    rows[day] = {row[0]: dict(zip(x["fields"], row)) for row in x["rows"]}


def old_close(code, day):
    path = SOURCE / "features" / code.lower() / "close.day.bin"
    index = bisect_left(calendar, day)
    with path.open("rb") as handle:
        first = int(struct.unpack("<f", handle.read(4))[0])
        if not first <= index < first + path.stat().st_size // 4 - 1:
            return np.nan
        handle.seek(4 + 4 * (index - first))
        return struct.unpack("<f", handle.read(4))[0]


anchors = {}
missing = []
two_day_error = []
for code in symbols:
    ratios = []
    for day in dates:
        record = rows[day].get(code)
        if record is None or record["adjclose"] is None:
            continue
        price = old_close(code, day)
        adjusted = float(record["adjclose"])
        if np.isfinite(price) and price > 0 and np.isfinite(adjusted) and adjusted > 0:
            ratios.append((day, price / adjusted))
    if ratios:
        anchors[code] = {"date": ratios[0][0], "scale": ratios[0][1]}
        if len(ratios) >= 2:
            two_day_error.append(abs(ratios[0][1] / ratios[1][1] - 1))
    else:
        missing.append(code)
errors = np.asarray(two_day_error)
report = {
    "symbols": len(symbols), "anchored": len(anchors), "missing_anchor_codes": missing,
    "anchor_dates": {day: sum(x["date"] == day for x in anchors.values()) for day in dates},
    "two_day_scale_comparison": {"count": len(errors), "p99_error": float(np.quantile(errors, .99)),
                                 "max_error": float(np.max(errors)), "above_1e-5": int((errors > 1e-5).sum())},
    "source_hashes": {day: hashlib.sha256((AUDIT / "marketwide_eod_tail" / f"{day}.json").read_bytes()).hexdigest() for day in dates},
    "individual_test_prices_output": False,
}
(AUDIT / "dolt_bridge_anchor_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
