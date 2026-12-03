"""Archive pre-2026 exchange ETF share counts for creation/redemption research."""

import calendar
import itertools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from quantlab.paper.ifind import query

from .stability_v2_data import ROOT


OUT = ROOT/"share_flows_train"
RAW = OUT/"raw"
CODES = ("510300.SH","588000.SH","513120.SH","513310.SH")


def collect(job):
    code,left,right = job
    path = RAW/f"{code}_{left}_{right}.json"
    if not path.exists():
        result = query("get_security_indicators",{"market":"基金","query":
                       f"查询{code}从{left}至{right}的每日场内流通份额，返回逐日表。"})
        parse(result,job)
        path.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    return parse(json.loads(path.read_text(encoding="utf-8")),job)


def parse(payload,job):
    code,left,right = job
    answer = payload["data"]["answer"]
    assert "截断" not in answer
    header,_,*body = [line.strip("|").split("|") for line in answer.splitlines() if line.startswith("|")]
    column = next(i for i,h in enumerate(header) if h.startswith("场内流通份额"))
    scale = {"份":1,"万份":1e4,"亿份":1e8}[re.search(r"单位[：:]\s*([^）)]+)",header[column])[1].strip()]
    date_col = header.index("日期")
    code_col = header.index("证券代码")
    expected = {(left+timedelta(days=i)).strftime("%Y%m%d") for i in range((right-left).days+1)}
    assert all(row[code_col]==code for row in body)
    assert {row[date_col] for row in body}==expected and len(body)==len(expected)
    return [(code,row[date_col],float(row[column])*scale) for row in body]


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    jobs = []
    for year,month,code in itertools.product((2024,2025),range(1,13,2),CODES):
        a = date(year,month,1)
        b = date(year,month+1,calendar.monthrange(year,month+1)[1])
        jobs.append((code,a,b))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(collect,job) for job in jobs]
        rows = [row for future in futures for row in future.result()]
    result = pd.DataFrame(rows,columns=["code","date","shares"]).sort_values(["date","code"])
    assert result.date.max()=="20251231" and (result.shares>0).all()
    assert not result.duplicated(["date","code"]).any()
    result.to_csv(OUT/"shares_daily_2024_2025.csv",index=False)
    print(result.groupby("code").date.agg(["count","min","max"]).to_string())


if __name__=="__main__":
    main()
