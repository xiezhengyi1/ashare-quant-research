"""Build dated forward inputs from saved public quotes and date-keyed iFinD reports."""
import csv
import hashlib
import io
import json
import math
import os
import re
import struct
from collections import Counter
from datetime import datetime
from pathlib import Path

import collect_20261201 as collection
from collect_20261201 import AUDIT, MARKET, dolt_rows, verify_dolt_commit, write_snapshot

PROVIDER = AUDIT / "test_csi800_2025_20261130_dolt"


def csv_write(name, rows):
    path = HERE / name
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        write_snapshot(path, handle.getvalue().encode())
    return path


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_ifind(name):
    raw = json.loads((HERE / f"{name}_raw.json").read_bytes())
    answer = json.loads(raw["content"][0]["text"])["data"]["answer"]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in
            answer["sub_answer_1"].splitlines() if line.startswith("|")]


def exchange_first(code):
    symbol, exchange = code.split(".")
    return exchange + symbol


def read_quotes():
    rows = {}
    for path in sorted((HERE / "tencent_raw").glob("*.txt")):
        content = path.read_bytes().decode("gb18030")
        for code, record in re.findall(r'v_([a-z]{2}\d{6})="([^"]*)"', content):
            values = record.split("~")
            if len(values) > 48 and values[30].startswith(TENCENT_DATE):
                rows[code.upper()] = values
    return rows


def verify_ifind_sample(trade_rows):
    path = HERE / "ifind_raw.json"
    if not path.exists():
        return 0
    raw = json.loads(path.read_bytes())
    answer = json.loads(raw["content"][0]["text"])["data"]["answer"]
    comparisons = 0
    for line in answer.splitlines()[2:]:
        code, _, date, low, _, close, high, op = line.strip("|").split("|")
        assert date == TENCENT_DATE
        assert trade_rows[exchange_first(code)][:4] == [float(value) for value in (op, high, low, close)]
        comparisons += 1
    return comparisons


def binary_value(code, field, index):
    path = PROVIDER / "features" / code.lower() / f"{field}.day.bin"
    with path.open("rb") as handle:
        first = int(struct.unpack("<f", handle.read(4))[0])
        if index < first:
            return math.nan
        handle.seek(4 * (index - first + 1))
        return struct.unpack("<f", handle.read(4))[0]


def main():
    today_path = HERE / f"dolt_{DAY}.json"
    anchor_path = HERE / f"dolt_{PREVIOUS}_anchor.json"
    for path in (today_path, anchor_path):
        verify_dolt_commit(path, COMMIT)
    source_rows = dolt_rows(today_path)
    trade_rows = {code: row for code, row in source_rows.items()
                  if re.fullmatch(r"(?:SH6[08]|SZ[03]0|BJ92)\d{4}", code)}
    anchor = dolt_rows(anchor_path)
    calendar = (PROVIDER / "calendars/day.txt").read_text().splitlines()
    historical = {line.split("\t")[0] for line in (PROVIDER / "instruments/all.txt").read_text().splitlines()}
    if PREVIOUS == calendar[-1]:
        cached_path = AUDIT / "marketwide_eod_tail" / f"{PREVIOUS}.json"
        cached = {r[0]: r[1:] for r in json.loads(cached_path.read_bytes())["rows"]}
        prior_members = {code for code, first, last in (line.split("\t") for line in
                         (PROVIDER / "instruments/csi800_pit.txt").read_text().splitlines())
                         if first <= PREVIOUS <= last}
        prior_factors = {code: binary_value(code, "factor", len(calendar) - 1) for code in historical}
    else:
        previous_dir = MARKET if PREVIOUS == "2026-12-01" else MARKET / PREVIOUS
        cached_path = previous_dir / f"dolt_{PREVIOUS}.json"
        cached = dolt_rows(cached_path)
        prior_manifest = json.loads((previous_dir / f"manifest_{PREVIOUS}.json").read_bytes())
        prior_bars_path = MARKET / f"bars_{PREVIOUS}.csv"
        assert hash_file(prior_bars_path) == prior_manifest["bars_sha256"]
        with prior_bars_path.open(encoding="utf-8", newline="") as handle:
            previous_bars = list(csv.DictReader(handle))
        prior_members = {row["code"] for row in previous_bars if row["csi800_member"] == "1"}
        prior_factors = {row["code"]: float(row["factor"]) for row in previous_bars if row["factor"]}
    assert {code: row[:4] for code, row in anchor.items()} == {code: row[:4] for code, row in cached.items()}
    membership = json.loads((HERE / "baostock_membership.json").read_bytes())
    assert membership["query_date"] == DAY
    assert [(r["calendar_date"], r["is_trading_day"]) for r in membership["calendar"]] == [(PREVIOUS, "1"), (DAY, "1")]
    groups = {family: {row["code"].replace(".", "").upper(): row for row in membership[family]}
              for family in ("csi300", "csi500")}
    assert len(groups["csi300"]) == 300 and len(groups["csi500"]) == 500
    assert not groups["csi300"].keys() & groups["csi500"].keys()
    members = groups["csi300"] | groups["csi500"]
    member_rows = []
    for family, group in groups.items():
        for code, row in sorted(group.items()):
            member_rows.append(dict(code=code, date=DAY, family=family, source="Baostock",
                                    provider_update_date=row["updateDate"]))
    membership_file = csv_write(f"membership_{DAY}.csv", member_rows)
    events = {exchange_first(r[2]): float(r[7]) for r in parse_ifind("ifindcorp01")
              if r[12] == TENCENT_DATE and re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", r[2])}
    suspension_rows = parse_ifind("ifindevents")[2:]
    suspensions = {exchange_first(r[0]) for r in suspension_rows if r[4] == DAY or
                   ("连续停牌" in r[8] and r[4] < DAY and "退市" not in r[7])}
    quotes = read_quotes()
    inactivity = MARKET / "inactive_codes.csv"
    with inactivity.open(encoding="utf-8", newline="") as handle:
        inactive = {row["code"]: row for row in csv.DictReader(handle) if row["effective_date"] <= DAY}
    data = []
    comparison = Counter()
    quote_exceptions = {}
    references = []
    for code in sorted(trade_rows.keys() | members.keys() | historical | suspensions):
        if code in trade_rows:
            status, source = "traded", "DoltHub"
        elif code in inactive:
            status, source = inactive[code]["status"], inactive[code]["source"]
        elif code in suspensions:
            status, source = "suspended", "iFinD"
        else:
            status, source = "missing", ""
        is_member = code in members
        result = dict(code=code, date=DAY, open=None, high=None, low=None, close=None, volume_shares=None,
                      amount_cny=None, prev_close=None, status=status, factor=None, adjusted_close=None,
                      csi800_member=int(is_member), source=source,
                      prior_unadjusted_close=None, adjustment_multiplier=None, ex_right_reference=None,
                      upper_limit=None, lower_limit=None, prior_provider_factor=None,
                      dolt_adjusted_close=None, adjusted_volume=None)
        if status == "traded":
            op, hi, lo, close, adjusted, lots, amount_thousand = trade_rows[code]
            chart = quotes.get(code)
            reference = None
            if chart:
                observed = (float(chart[5]), float(chart[33]), float(chart[34]), float(chart[3]))
                if observed == (op, hi, lo, close):
                    comparison["tencent_ohlc_equal"] += 1
                    reference = float(chart[4]) or None
                    result.update(source="DoltHub;Tencent", prev_close=reference,
                                  upper_limit=float(chart[47]) or None, lower_limit=float(chart[48]) or None)
                    if abs(float(chart[57]) * 10000 - amount_thousand * 1000) < 1.01:
                        comparison["tencent_amount_within_cny"] += 1
                    else:
                        quote_exceptions[code] = "amount differs by more than 1 CNY"
                else:
                    comparison["tencent_ohlc_different"] += 1
                    quote_exceptions[code] = "OHLC differs"
            else:
                quote_exceptions[code] = "no dated quote"
            result.update(open=op, high=hi, low=lo, close=close, volume_shares=round(lots * 100),
                          amount_cny=round(amount_thousand * 1000, 2), dolt_adjusted_close=adjusted)
            if code in anchor:
                prior_raw, prior_adj = anchor[code][3:5]
                result["prior_unadjusted_close"] = prior_raw
                if reference and abs(reference - prior_raw) > 0.005:
                    result["ex_right_reference"] = reference
                    references.append(dict(code=code, date=DAY, prior_close=prior_raw, reference=reference,
                                           ifind_cash_per_share=events.get(code)))
                if code in prior_factors and reference and prior_raw and prior_adj:
                    prior_provider = prior_factors[code]
                    multiplier = prior_raw / reference
                    if math.isfinite(prior_provider):
                        assert prior_provider > 0
                        if math.isclose(multiplier, 1) or (code in events and
                                abs(prior_raw - events[code] - reference) <= 0.01001):
                            factor = prior_provider * multiplier
                            result.update(prior_provider_factor=prior_provider, adjustment_multiplier=multiplier,
                                          factor=factor, adjusted_close=close * factor, adjusted_volume=lots / factor)
                            if result["ex_right_reference"] is not None:
                                result["source"] += ";iFinD corporate action"
        data.append(result)

    if references:
        csv_write(f"price_reference_changes_{DAY}.csv", references)
    bars_file = csv_write(f"bars_{DAY}.csv", data)
    provider_file = csv_write(f"provider_coverage_{DAY}.csv", [row for row in data if row["code"] in historical])
    status_counts = {}
    for name, scope in (("all", data), ("csi800", [r for r in data if r["csi800_member"]]),
                        ("historical_provider", [r for r in data if r["code"] in historical])):
        status_counts[name] = dict(Counter(r["status"] for r in scope))
        status_counts[name]["traded_without_verified_adjustment"] = sum(
            r["status"] == "traded" and r["factor"] is None for r in scope)
    coverage = {"market_complete": False,
                "provider_complete": not status_counts["historical_provider"].get("missing") and
                not status_counts["historical_provider"]["traded_without_verified_adjustment"],
                "csi800_complete": not status_counts["csi800"].get("missing") and
                not status_counts["csi800"]["traded_without_verified_adjustment"]}
    query_sources = [anchor_path, HERE / f"dolt_{DAY}.json", HERE / "baostock_membership.json",
                     *sorted(HERE.glob("ifind*_raw.json")), *sorted((HERE / "tencent_raw").glob("*.txt"))]
    manifest = dict(date=DAY, previous_session=PREVIOUS, market_bar_rows=len(data), dolt_traded_rows=len(trade_rows),
                    dolt_raw_rows=len(source_rows), dolt_excluded_non_equity=sorted(source_rows.keys() - trade_rows.keys()),
                    csi800_members=len(members), csi800_additions=sorted(members.keys() - prior_members),
                    csi800_removals=sorted(prior_members - members.keys()), coverage=coverage, status=status_counts,
                    tencent_comparison=dict(comparison), tencent_current_date_quotes=len(quotes),
                    ifind_sample_ohlc_equal=verify_ifind_sample(trade_rows),
                    tencent_quote_exceptions=quote_exceptions, inactive_codes_sha256=hash_file(inactivity),
                    bars_sha256=hash_file(bars_file), membership_sha256=hash_file(membership_file),
                    provider_coverage_sha256=hash_file(provider_file), dolt_frozen_commit=COMMIT,
                    source_sha256={p.relative_to(HERE).as_posix(): hash_file(p) for p in query_sources},
                    tencent_collected_at=(HERE / "tencent_collected_at.txt").read_text().strip(),
                    baostock_collected_at=(HERE / "membership_collected_at.txt").read_text().strip(),
                    ifind_capture_local_mtime={p.name: datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()
                                               for p in sorted(HERE.glob("ifind*_raw.json"))},
                    dolt_snapshot_local_mtime={p.name: datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()
                                              for p in query_sources[:2]},
                    last_session_discrepancies=0, previous_raw_snapshot_sha256=hash_file(cached_path),
                    adjustment_method=(
                        "Prior provider factor multiplied by prior unadjusted close divided by explicitly supplied "
                        "Tencent prior-close (exchange ex-reference where applicable), with cash adjustment "
                        "confirmed by iFinD; adjusted close = raw close × factor; adjusted volume is trading lots "
                        "divided by factor, matching historical Qlib volume"),
                    market_coverage_note="Frozen traded cross-section plus separately identified suspensions and historical "
                    "provider rows. No independently verified all-listed security master is included.")
    body = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    write_snapshot(HERE / f"manifest_{DAY}.json", body.replace("\n", os.linesep).encode())
    if HERE != MARKET:
        for path in (bars_file, membership_file, HERE / f"manifest_{DAY}.json"):
            write_snapshot(MARKET / path.name, path.read_bytes())
    print({key: manifest[key] for key in ("date", "market_bar_rows", "dolt_traded_rows", "csi800_members",
                                         "coverage", "status", "tencent_comparison")})


if __name__ == "__main__":
    args = collection.arguments(__doc__).parse_args()
    collection.configure(args)
    DAY, PREVIOUS, COMMIT, HERE = collection.DAY, collection.PREVIOUS, collection.COMMIT, collection.HERE
    TENCENT_DATE = DAY.replace("-", "")
    main()
