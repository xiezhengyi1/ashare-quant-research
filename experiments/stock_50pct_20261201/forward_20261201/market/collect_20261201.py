"""Collect exact-date public snapshots used for the December 1 forward run."""
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlencode
from urllib.request import urlopen

MARKET = Path(__file__).resolve().parent
HERE = MARKET
AUDIT = MARKET.parents[1] / "data_audit"
DAY = "2026-12-01"
PREVIOUS = "2026-11-30"
DOLT = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"
COMMIT = "33nok484pemnga1u51tnvja862rfang1"
FIELDS = "symbol,open,high,low,close,adjclose,volume,amount"


def dolt_rows(path):
    result = json.loads(path.read_bytes())
    assert result["query_execution_status"] == "Success", result
    row = result["rows"][0]
    bars = json.loads(row["bars"]) if isinstance(row["bars"], str) else row["bars"]
    assert len(bars) == int(row["n"])
    return {bar[0]: bar[1:] for bar in bars}


def verify_dolt_commit(path, commit):
    result = json.loads(path.read_bytes())
    assert f"AS OF '{commit}'" in result["sql_query"], f"Unexpected frozen Dolt commit in {path}"


def write_snapshot(path, payload):
    if path.exists():
        assert path.read_bytes() == payload, f"Snapshot already exists with different content: {path}"
    else:
        with path.open("xb") as handle:
            handle.write(payload)


def fetch_dolt():
    for day, filename in [(DAY, f"dolt_{DAY}.json"), (PREVIOUS, f"dolt_{PREVIOUS}_anchor.json")]:
        sql = (f"SELECT count(*) AS n, JSON_ARRAYAGG(JSON_ARRAY({FIELDS})) AS bars "
               f"FROM final_a_stock_eod_price AS OF '{COMMIT}' WHERE tradedate='{day}'")
        path = HERE / filename
        if not path.exists():
            with urlopen(f"{DOLT}?{urlencode({'q': sql})}", timeout=60) as response:
                payload = response.read()
            saved = json.loads(payload)
            assert saved["query_execution_status"] == "Success", saved["query_execution_message"]
            assert int(saved["rows"][0]["n"]) > 0, f"Dolt has no data in {COMMIT} for {day}"
            write_snapshot(path, payload)
        verify_dolt_commit(path, COMMIT)


def fetch_tencent():
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    assert now.date().isoformat() == DAY and now.hour >= 15, "Tencent requires the requested date after 15:00 China time"
    codes = sorted(dolt_rows(HERE / f"dolt_{DAY}.json"))
    directory = HERE / "tencent_raw"
    directory.mkdir(exist_ok=True)

    def fetch(offset):
        path = directory / f"{offset:04d}.txt"
        if path.exists():
            return
        listing = ",".join(code.lower() for code in codes[offset:offset + 70])
        with urlopen(f"https://qt.gtimg.cn/q={listing}", timeout=35) as response:
            payload = response.read()
        write_snapshot(path, payload)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, range(0, len(codes), 70)))


def fetch_membership():
    import baostock as bs

    path = HERE / "baostock_membership.json"
    if path.exists():
        return
    login = bs.login()
    assert login.error_code == "0", login.error_msg
    queries = {"calendar": bs.query_trade_dates(start_date=PREVIOUS, end_date=DAY),
               "csi300": bs.query_hs300_stocks(date=DAY),
               "csi500": bs.query_zz500_stocks(date=DAY)}
    results = {"query_date": DAY, "source": "Baostock", "version": bs.__version__}
    for key, result in queries.items():
        assert result.error_code == "0", result.error_msg
        rows = []
        while result.next():
            rows.append(dict(zip(result.fields, result.get_row_data())))
        results[key] = rows
    bs.logout()
    write_snapshot(path, json.dumps(results, ensure_ascii=False, indent=2).encode())


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--date", default=DAY)
    parser.add_argument("--previous-session", default=PREVIOUS)
    parser.add_argument("--dolt-commit", default=COMMIT)
    return parser


def configure(args):
    global HERE, DAY, PREVIOUS, COMMIT
    day = datetime.strptime(args.date, "%Y-%m-%d").date().isoformat()
    previous = datetime.strptime(args.previous_session, "%Y-%m-%d").date().isoformat()
    assert previous < day
    assert day <= datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    assert day == DAY or args.dolt_commit != COMMIT, "Supply the frozen Dolt commit for the requested date"
    HERE = MARKET if day == DAY else MARKET / day
    DAY, PREVIOUS, COMMIT = day, previous, args.dolt_commit


if __name__ == "__main__":
    collectors = {"dolt": fetch_dolt, "tencent": fetch_tencent, "membership": fetch_membership}
    parser = arguments(__doc__)
    parser.add_argument("source", choices=collectors)
    args = parser.parse_args()
    configure(args)
    HERE.mkdir(exist_ok=True)
    source = args.source
    stamp = HERE / f"{source}_collected_at.txt"
    if not stamp.exists():
        collectors[source]()
        time = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
        write_snapshot(stamp, (time + "\n").encode())
