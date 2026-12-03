"""Archive Eastmoney's complete record-date report and derive covered actions."""
import argparse
from datetime import date
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from . import ledger, market_adapter

# Same endpoint and field selection as data_audit/get_em_dividends.py.
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS = ("SECUCODE,SECURITY_NAME_ABBR,BONUS_RATIO,IT_RATIO,PRETAX_BONUS_RMB,PLAN_NOTICE_DATE,"
          "EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,REPORT_DATE,ASSIGN_PROGRESS,IMPL_PLAN_PROFILE,NOTICE_DATE,PUBLISH_DATE")


def query(day):
    return dict(reportName="RPT_SHAREBONUS_DET", columns=FIELDS, pageSize=500,
                sortColumns="EQUITY_RECORD_DATE,SECURITY_CODE", sortTypes="1,1",
                filter=f"(EQUITY_RECORD_DATE='{day}')")


def retrieve(day):
    params = query(day)
    archives = []
    page = 1
    while True:
        url = f"{URL}?{urlencode(dict(params, pageNumber=page))}"
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        payload = json.loads(raw)
        if not payload["success"] or payload["result"] is None:
            raise ValueError(f"Unverified data coverage: {payload['message']}")
        archives.append({"url": url, "sha256": ledger.digest(raw),
                         "base64": ledger.base64.b64encode(raw).decode()})
        if page >= payload["result"]["pages"]:
            break
        page += 1
    return {"session": day, "retrieved_at": ledger.now().isoformat(), "pages": archives}


def validate(archive, day):
    params = query(day)
    rows = []
    totals = set()
    ledger.require(archive["session"] == day and archive["pages"], "wrong or empty report archive")
    for page, artifact in enumerate(archive["pages"], 1):
        expected = f"{URL}?{urlencode(dict(params, pageNumber=page))}"
        ledger.require(artifact["url"] == expected, "unexpected record-date query URL")
        payload = json.loads(ledger.thaw(artifact))
        ledger.require(payload["success"] and payload["result"] is not None, "source did not confirm coverage")
        report = payload["result"]
        totals.add((report["count"], report["pages"]))
        rows.extend(report["data"])
    ledger.require(totals == {(len(rows), len(archive["pages"]))} or
                   (totals == {(0, 0)} and len(archive["pages"]) == 1 and not rows),
                   "report page and row counts are inconsistent")
    ledger.require(all(row["EQUITY_RECORD_DATE"].split()[0] == day for row in rows),
                   "report includes another equity record date")
    ledger.require(len({json.dumps(row, sort_keys=True) for row in rows}) == len(rows),
                   "duplicate records in report")
    return rows, sorted(totals)[0]


def code(row):
    number, exchange = row["SECUCODE"].split(".")
    return exchange + number


def write_once(path, value):
    if path.exists():
        ledger.require(ledger.read(path) == value, f"different evidence already exists: {path}")
    else:
        ledger.publish(path, value)


def collect(day, directory, ledger_root, demo_using_frozen_intent=None):
    date.fromisoformat(day)
    ledger.require(ledger.now() >= ledger.cutoff(day, 15), "wait until the record session closes")
    intent_day = demo_using_frozen_intent or day
    symbols, _ = market_adapter.focus(ledger_root, intent_day)
    raw = directory / f"eastmoney_record_date_{day}.json"
    archive = ledger.read(raw) if raw.exists() else retrieve(day)
    rows, (row_count, page_count) = validate(archive, day)
    write_once(raw, archive)
    hits = [row for row in rows if code(row) in symbols]
    candidate_codes = sorted({code(row) for row in hits})
    result = {
        "session": day, "demonstration": demo_using_frozen_intent is not None,
        "intent_execute_used_for_focus": intent_day, "report_rows": row_count, "report_pages": page_count,
        "record_date_codes": sorted({code(row) for row in rows}), "focus_symbols": symbols,
        "matches_requiring_announcement_verification": hits,
    }
    write_once(directory / f"record_date_coverage_{day}.json", result)
    if not candidate_codes:
        actions = {
            "session": day, "source": "Eastmoney RPT_SHAREBONUS_DET, complete equity record-date report",
            "record_date_coverage": symbols, "evidence_sha256": {raw.name: ledger.digest(raw.read_bytes())},
            "cash_distributions": [], "share_distributions": [],
        }
        name = f"demo_actions_{day}.json" if demo_using_frozen_intent else f"actions_{day}.json"
        write_once(directory / name, actions)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ledger", type=Path, default=ledger.HERE / "live")
    parser.add_argument("--demo-using-frozen-intent")
    args = parser.parse_args()
    result = collect(args.session, args.output, args.ledger, args.demo_using_frozen_intent)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
