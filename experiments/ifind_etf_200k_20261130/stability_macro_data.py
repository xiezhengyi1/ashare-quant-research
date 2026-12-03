"""Collect 2024–25 macro series only, in chunks smaller than the iFinD row cap."""

import calendar
import itertools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from quantlab.paper.ifind import query

from .stability_v2_data import ROOT


OUT = ROOT/"macro_train"
RAW = OUT/"raw"
END = "2025-12-31"
SERIES = {"usdcny_mid":"中间价:美元兑人民币","cn_govt10y":"中债国债即期收益率:10年",
          "us_treasury10y":"美国:国债收益率:10年"}


def collect(job):
    name,start,end = job
    final = RAW/f"{name}_{start}_{end}.json"
    if not final.exists():
        payload = query("fetch_edb",{"query":f"请列出{start}到{end}的日频指标“{SERIES[name]}”全量逐日数据，请勿重采样。"})
        parse(payload,job)
        final.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
    return name,parse(json.loads(final.read_text(encoding="utf-8")),job)


def parse(payload,job):
    name,start,end = job
    response = payload["data"]
    assert any(row["指标名称"].replace("：",":")==SERIES[name] and row["频率"]=="D"
               for row in response["indicator_description"])
    assert "截断" not in response["answer"]
    observations = re.findall(r"\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*([+-]?\d+(?:\.\d+)?)\s*\|",response["answer"])
    days = [day for day,_ in observations]
    assert 45<=len(days)<=72 and len(days)==len(set(days))
    assert all(start<=day<=end for day in days)
    return observations


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    jobs = []
    for year,month,name in itertools.product((2024,2025),(1,4,7,10),SERIES):
        start = date(year,month,1).isoformat()
        end = date(year,month+2,calendar.monthrange(year,month+2)[1]).isoformat()
        jobs.append((name,start,end))
    with ThreadPoolExecutor(max_workers=2) as pool:
        handles = [pool.submit(collect,job) for job in jobs]
        values = [(name,day,float(value)) for job in handles for name,rows in [job.result()] for day,value in rows]
    frame = pd.DataFrame(values,columns=["series","observation_date","value"]).sort_values(["series","observation_date"])
    assert not frame.duplicated(["series","observation_date"]).any() and frame.observation_date.max()<=END
    frame.to_csv(OUT/"series_2024_2025.csv",index=False)
    print(frame.groupby("series").observation_date.agg(["size","min","max"]).to_string())


if __name__=="__main__":
    main()
