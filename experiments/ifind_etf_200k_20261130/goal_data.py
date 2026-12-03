"""Archive sector ETF price data for the 200k return-target research."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pandas as pd

from .collect import OUT


ROOT = OUT / "return_goal"
RAW = ROOT / "raw"
NEW_GROUPS = {
    "512480.SH": "semiconductors",
    "515880.SH": "communications",
    "512400.SH": "nonferrous metals",
    "516780.SH": "rare earth",
    "562500.SH": "robotics",
    "516160.SH": "new energy",
    "512660.SH": "defense",
    "513180.SH": "HK technology",
    "512880.SH": "brokerages",
    "515220.SH": "coal",
    "512890.SH": "domestic dividend",
    "512100.SH": "domestic small cap",
    "516510.SH": "cloud computing",
    "159928.SZ": "consumer staples",
}
WINDOWS = (("2024-01-01", "2024-12-31"), ("2025-01-01", "2026-11-30"))


def fetch(task):
    code, span, adjusted = task
    start, end = span
    ticker, exchange = code.split(".")
    symbol = f"{exchange.lower()}{ticker}"
    style = "hfq" if adjusted else ""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{start},{end},640,{style}"
    path = RAW / f"{code}_{start}_{end}_{style or 'raw'}.json"
    if not path.exists():
        body = subprocess.run(["curl.exe", "-fsS", "--max-time", "25", url], check=True, capture_output=True).stdout
        payload = json.loads(body)
        assert payload["code"] == 0 and symbol in payload["data"]
        path.write_text(json.dumps({"source": url, "payload": payload}, ensure_ascii=False), encoding="utf-8")
    payload = json.loads(path.read_text(encoding="utf-8"))["payload"]["data"][symbol]
    bars = payload.get("hfqday", payload.get("day")) if adjusted else payload["day"]
    frame = pd.DataFrame([row[:6] for row in bars], columns=["date", "open", "close", "high", "low", "lots"])
    assert frame.date.is_unique and frame.date.between(start, end).all()
    return frame.assign(code=code, adjusted=adjusted)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    tasks = list(product(NEW_GROUPS, WINDOWS, (False, True)))
    with ThreadPoolExecutor(max_workers=6) as pool:
        requests = [pool.submit(fetch, task) for task in tasks]
        data = pd.concat([request.result() for request in requests], ignore_index=True)
    fields = ["open", "close", "high", "low", "lots"]
    data[fields] = data[fields].astype(float)
    assert not data.duplicated(["code", "date", "adjusted"]).any()
    assert (data[fields] > 0).all().all()
    data = data.sort_values(["code", "adjusted", "date"])
    data.to_csv(ROOT / "sector_daily.csv", index=False)
    print(data.groupby(["code", "adjusted"]).date.agg(["min", "max", "size"]).to_string())


if __name__ == "__main__":
    main()
