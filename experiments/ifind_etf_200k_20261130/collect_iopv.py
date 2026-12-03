"""Archive iFinD daily IOPV and reconcile it to the ETF price panel."""

import calendar
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from quantlab.paper.ifind import query

from .collect import OUT
from .extended_data import MASTER


CROSS_BORDER = ("513030.SH", "513080.SH", "513100.SH", "513120.SH", "513500.SH", "513520.SH")
RAW = OUT / "iopv" / "raw"
DEST = RAW.parent / "daily_iopv.csv"


def rows(payload, code, start, end):
    data = payload["data"]
    answer = data["answer"]
    assert "截断" not in answer and data["indicators_params"]["收盘价"]["复权方式"] == "不复权"
    header, _, *body = [line.strip("|").split("|") for line in answer.splitlines() if line.startswith("|")]
    fields = {}
    for key, name in {"code": "证券代码", "date": "日期", "close": "收盘价",
                      "iopv": "IOPV（", "provider_percent": "IOPV溢价率"}.items():
        fields[key] = next(i for i, column in enumerate(header) if column.startswith(name))
    items = [{key: row[i].strip() for key, i in fields.items()} for row in body]
    days = {(start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end-start).days+1)}
    assert len(items) == len(days) and {r["date"] for r in items} == days and {r["code"] for r in items} == {code}
    return items


def fetch(job):
    code, start, end = job
    path = RAW / f"{code}_{start}_{end}.json"
    if not path.exists():
        payload = query("get_security_indicators", {"market": "基金", "query":
                        f"{code} {start}至{end}逐日不复权收盘价、IOPV、IOPV溢价率，返回完整日线"})
        rows(payload, *job)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return rows(json.loads(path.read_text(encoding="utf-8")), *job)


def jobs_for(years):
    jobs = []
    for year in years:
        for month in range(1, 13, 2):
            start = date(year, month, 1)
            end = min(date(year, month + 1, calendar.monthrange(year, month + 1)[1]), date(2026, 11, 30))
            jobs.extend((code, start, end) for code in CROSS_BORDER)
    return jobs


def reconcile(groups, last_day):
    df = pd.DataFrame(row for group in groups for row in group)
    market = pd.read_csv(MASTER, dtype={"date":str})
    market = market.loc[market.code.isin(CROSS_BORDER) & market.date.between("20250101", last_day),
                        ["code", "date", "close"]]
    joined = market.merge(df, on=["code", "date"], validate="one_to_one", suffixes=("", "_provider"))
    assert len(joined) == len(market)
    for name in ["close_provider", "iopv", "provider_percent"]:
        joined[name] = pd.to_numeric(joined[name].replace({"": None, "--": None}), errors="raise")
    assert joined.close.equals(joined.close_provider)
    assert (joined.iopv.dropna() > 0).all()
    calculated = joined.close / joined.iopv - 1
    assert (calculated.mul(100).sub(joined.provider_percent).abs().dropna() < .001).all()
    # The fund manager announced an IOPV error and intraday halt on this date.
    bad_reference = joined.code.eq("513520.SH") & joined.date.eq("20261008")
    joined["premium"] = calculated.mask(bad_reference)
    return joined.sort_values(["date", "code"])


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(fetch, job) for job in jobs_for((2025, 2026))]
        groups = [request.result() for request in requests]
    joined = reconcile(groups, "20261130")
    joined.to_csv(DEST, index=False)
    print(joined.groupby("code").premium.agg(["count", "size", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
