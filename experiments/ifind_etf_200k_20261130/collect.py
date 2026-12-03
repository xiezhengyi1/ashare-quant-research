"""Collect complete iFinD daily bars in two-month requests."""

import calendar
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from quantlab.paper.ifind import query


OUT = Path(__file__).resolve().parent
CODES = ("510300.SH", "513120.SH", "588000.SH")
START = date(2024, 1, 1)
END = date(2026, 11, 30)


def fetch(code, start, end):
    path = OUT / "raw" / f"{code}_{start}_{end}.json"
    if path.exists():
        return
    payload = query("get_security_indicators", {
        "market": "基金",
        "query": f"{code} {start}至{end}逐日不复权开盘价、收盘价、成交量（份），返回完整日线",
    })
    parse(payload, code, start, end)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def parse(payload, code, start, end):
    data = payload["data"]
    lines = [line.strip("|").split("|") for line in data["answer"].splitlines() if line.startswith("|")]
    header, _, *body = lines
    assert data["indicators_params"]["开盘价"]["复权方式"] == "不复权"
    assert data["indicators_params"]["收盘价"]["复权方式"] == "不复权"
    idx = {key: next(i for i, name in enumerate(header) if name.strip().startswith(key))
           for key in ("证券代码", "日期", "开盘价", "收盘价", "成交量")}
    volume_header = header[idx["成交量"]]
    unit = re.search(r"单位[：:]\s*([^）)]+)", volume_header)
    unit = unit[1].strip() if unit else data["indicators_params"]["成交量"]["单位"].strip()
    factor = {"股": 1, "份": 1, "手": 100, "万": 1e4, "万股": 1e4, "万份": 1e4, "万手": 1e6,
              "亿": 1e8, "亿股": 1e8, "亿份": 1e8, "亿手": 1e10}[unit]
    rows = [dict(code=r[idx["证券代码"]].strip(), date=r[idx["日期"]].strip(),
                 open=r[idx["开盘价"]].strip(), close=r[idx["收盘价"]].strip(),
                 volume=r[idx["成交量"]].strip()) for r in body]
    rows = [r for r in rows if r["code"] == code]
    expected = {(start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end-start).days+1)}
    assert "截断" not in data["answer"] and {r["date"] for r in rows} == expected and len(rows) == len(expected), (code, start, end)
    trading = [dict(code=code, date=r["date"], open=float(r["open"]), close=float(r["close"]),
                    volume=float(r["volume"]) * factor) for r in rows if r["open"] and r["open"] != "--"]
    assert trading and all(min(r["open"], r["close"], r["volume"]) > 0 for r in trading)
    return trading


def main():
    (OUT / "raw").mkdir(exist_ok=True)
    jobs = []
    for year in range(START.year, END.year + 1):
        for month in range(1, 13, 2):
            start = date(year, month, 1)
            if start > END:
                break
            end = min(END, date(year, month + 1, calendar.monthrange(year, month + 1)[1]))
            jobs.extend((code, start, end) for code in CODES)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, *job) for job in reversed(jobs)]
        for future in futures:
            future.result()
    rows = []
    for code, start, end in jobs:
        path = OUT / "raw" / f"{code}_{start}_{end}.json"
        rows.extend(parse(json.loads(path.read_text(encoding="utf-8")), code, start, end))
    bars = pd.DataFrame(rows).sort_values(["date", "code"])
    counts = bars.groupby("date").size()
    assert not bars.duplicated(["date", "code"]).any() and counts.eq(len(CODES)).all()
    bars.to_csv(OUT / "ifind_daily.csv", index=False)
    print(f"{len(rows)} bars, {len(counts)} common sessions, {counts.index[0]} to {counts.index[-1]}")


if __name__ == "__main__":
    main()
