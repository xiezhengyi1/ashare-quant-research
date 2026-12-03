"""Archive iFinD Hong Kong cash and options-implied index closes."""

import argparse
import calendar
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from quantlab.paper.ifind import query

from .stability import TRAIN_END, VALIDATION
from .stability_v2_data import ROOT


OUT = ROOT / "hk_option_risk_v24"
SERIES = ("VHSI.HK", "VHSCEI.HK", "HSI.HK", "HSCE.HK")
TRAIN = ("2024-01-01", TRAIN_END)


def windows(span):
    for stamp in pd.period_range(*span, freq="M"):
        year, month = stamp.year, stamp.month
        for first, last in ((1, 15), (16, calendar.monthrange(year, month)[1])):
            start = max(date(year, month, first).isoformat(), span[0])
            end = min(date(year, month, last).isoformat(), span[1])
            if start <= end:
                yield start, end


def parsed(payload, start, end):
    answer = payload["data"]["answer"]
    assert "截断" not in answer and "部分数据" not in answer
    fields = re.findall(r"\|\s*([A-Z]+\.HK)\s*\|[^|\n]*\|\s*(\d{8})\s*\|\s*(\d+(?:\.\d+)?)\s*\|", answer)
    data = pd.DataFrame(fields, columns=["code", "date", "close"])
    data.date = pd.to_datetime(data.date, format="%Y%m%d")
    data.close = data.close.astype(float)
    assert set(data.code) == set(SERIES) and not data.duplicated(["date", "code"]).any()
    assert data.date.between(start, end).all() and data.close.gt(0).all()
    return data


def archived(start, end, folder):
    file = folder / f"{start}_{end}.json"
    if file.exists():
        return parsed(json.loads(file.read_text(encoding="utf-8")), start, end)
    result = query("get_security_indicators", {"market": "指数", "query":
        f"严格限{start}至{end}，查询 VHSI.HK、VHSCEI.HK、HSI.HK、HSCE.HK"
        " 逐日官方收盘点数，仅这四只指数、一个字段，全部记录，保留日期和代码。"})
    data = parsed(result, start, end)
    file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return data


def load(stage):
    moment = pd.read_csv(OUT / f"{stage}_hk_sessions.csv", parse_dates=["date"], index_col="date")
    assert list(moment) == list(SERIES) and moment.index.is_monotonic_increasing and moment.index.is_unique
    return moment


def collect(stage):
    if stage == "validation":
        from .stability_hk_option_v24 import read_lock
        read_lock()
    span = TRAIN if stage == "train" else VALIDATION
    folder = OUT / f"raw_{stage}"
    folder.mkdir(exist_ok=True, parents=True)
    holidays = pd.read_csv(OUT/f"{stage}_market_closures.csv", parse_dates=["date"])
    sessions = pd.bdate_range(*span).difference(pd.DatetimeIndex(holidays.date))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [pool.submit(archived, start, end, folder) for start, end in windows(span)]
        records = pd.concat([call.result() for call in results], ignore_index=True)
    panel = records.pivot(index="date", columns="code", values="close").loc[:, list(SERIES)]
    retained = panel.reindex(sessions).rename_axis("date")
    assert retained.notna().all().all()
    non_open = panel.loc[~panel.index.isin(sessions)]
    redundant = (non_open == retained.reindex(non_open.index, method="ffill")).all(axis=1)
    flags = non_open.assign(carried_forward=redundant)
    flags.to_csv(OUT/f"{stage}_excluded_vendor_rows.csv")
    retained.to_csv(OUT/f"{stage}_hk_sessions.csv")
    print(f"{len(retained)} verified HK session dates, {len(non_open)} excluded provider dates, "
          f"{redundant.sum()} exact previous closes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validation"))
    collect(cli.parse_args().stage)
