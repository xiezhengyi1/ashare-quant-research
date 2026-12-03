"""Cache market-wide raw daily bars for the 39-session extension and its overlap day."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DEST = HERE / "marketwide_eod_tail"
URL = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"
COMMIT = "3tocqvrbtib9u60fg7cdrfo73huuldjl"
FIELDS = "symbol,open,high,low,close,adjclose,volume,amount"


def save_day(day):
    date = day.strftime("%Y-%m-%d")
    path = DEST / f"{date}.json"
    if path.exists():
        return
    sql = (f"SELECT count(*) AS n, JSON_ARRAYAGG(JSON_ARRAY({FIELDS})) AS bars "
           f"FROM final_a_stock_eod_price AS OF '{COMMIT}' WHERE tradedate='{date}'")
    response = requests.get(URL,params={"q":sql},timeout=60)
    response.raise_for_status()
    body = response.json()
    assert body["query_execution_status"].lower() == "success", body["query_execution_message"]
    result = body["rows"][0]
    n = int(result["n"])
    if n:
        bars = json.loads(result["bars"]) if isinstance(result["bars"],str) else result["bars"]
        assert len(bars) == n
        path.write_text(json.dumps({"date":date,"commit":COMMIT,"fields":FIELDS.split(","),"rows":bars},
                                   separators=(",",":")),encoding="utf-8")
    print(date,n,flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    dates = pd.bdate_range("2026-09-29","2026-11-30")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(save_day,dates))
