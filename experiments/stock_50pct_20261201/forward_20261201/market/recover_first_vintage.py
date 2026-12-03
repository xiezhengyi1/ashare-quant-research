"""Reconstruct the first immutable December 1 trade-intent inputs."""
import csv
import hashlib
import io
import json
import os

from collect_20261201 import DAY, HERE, PREVIOUS, dolt_rows, write_snapshot

BARS_SHA = "6dc2b3121f35482210d02c7f78d5dd1268215f6765099f3ff40df514957dc7f2"
MANIFEST_SHA = "32a5c4bb10c083f11f567d46070b469f8e118aec3893da77e775eba1d846ffe1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    bars_name = f"bars_{DAY}.csv"
    manifest_name = f"manifest_{DAY}.json"
    current = json.loads((HERE / manifest_name).read_bytes())
    vintage = HERE / "vintages" / BARS_SHA
    vintage.mkdir(parents=True, exist_ok=True)
    with (HERE / bars_name).open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))
    anchor = dolt_rows(HERE / f"dolt_{PREVIOUS}_anchor.json")
    raw = dolt_rows(HERE / f"dolt_{DAY}.json")
    fields = list(data[0])
    for row in data:
        if row["status"] in ("delisted", "code_changed"):
            row.update(status="missing", source="")
        row["source"] = row["source"].removesuffix(";iFinD corporate action")
    for code in current["dolt_excluded_non_equity"]:
        op, high, low, close, adjusted, lots, amount = raw[code]
        row = dict.fromkeys(fields)
        row.update(code=code, date=DAY, open=op, high=high, low=low, close=close,
                   volume_shares=round(lots * 100), amount_cny=round(amount * 1000, 2),
                   status="traded", source="DoltHub", csi800_member=0,
                   dolt_adjusted_close=adjusted, prior_unadjusted_close=anchor[code][3])
        data.append(row)
    data.sort(key=lambda row: row["code"])
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
        write_snapshot(vintage / bars_name, handle.getvalue().encode())
    assert sha(vintage / bars_name) == BARS_SHA, sha(vintage / bars_name)

    provider_name = f"provider_coverage_{DAY}.csv"
    with (HERE / provider_name).open(encoding="utf-8", newline="") as handle:
        provider_codes = {row["code"] for row in csv.DictReader(handle)}
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in data if row["code"] in provider_codes)
        write_snapshot(vintage / provider_name, handle.getvalue().encode())
    manifest = {key: current[key] for key in ("date", "previous_session", "market_bar_rows", "dolt_traded_rows",
                                               "csi800_members", "csi800_additions", "csi800_removals")}
    manifest.update(market_bar_rows=5590, dolt_traded_rows=5578,
                    coverage=dict(market_complete=False, provider_complete=False, csi800_complete=True),
                    status={"all": {"traded": 5578, "suspended": 6, "missing": 6,
                                    "traded_without_verified_adjustment": 4652},
                            "csi800": {"traded": 800, "traded_without_verified_adjustment": 0},
                            "historical_provider": {"traded": 926, "missing": 6,
                                                    "traded_without_verified_adjustment": 0}},
                    tencent_comparison=dict(tencent_ohlc_equal=5573, tencent_amount_within_cny=5571,
                                            tencent_ohlc_different=5),
                    tencent_current_date_quotes=current["tencent_current_date_quotes"],
                    bars_sha256=BARS_SHA, membership_sha256=current["membership_sha256"],
                    provider_coverage_sha256=sha(vintage / provider_name),
                    dolt_frozen_commit=current["dolt_frozen_commit"],
                    source_sha256=current["source_sha256"],
                    tencent_collected_at=current["tencent_collected_at"],
                    baostock_collected_at=current["baostock_collected_at"],
                    dolt_snapshot_local_mtime=current["dolt_snapshot_local_mtime"],
                    last_session_discrepancies=0,
                    baseline_20261130_sha256=current["previous_raw_snapshot_sha256"],
                    adjustment_method=(
                        "11/30 Qlib factor multiplied by 11/30 unadjusted close divided by explicitly supplied "
                        "12/1 Tencent prior-close (exchange ex-reference where applicable), with cash adjustment "
                        "confirmed by iFinD; adjusted close = raw close × factor; adjusted volume is trading lots "
                        "divided by factor, matching historical Qlib volume"),
                    market_coverage_note=current["market_coverage_note"])
    body = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    write_snapshot(vintage / manifest_name, body.replace("\n", os.linesep).encode())
    assert sha(vintage / manifest_name) == MANIFEST_SHA, sha(vintage / manifest_name)
    member_name = f"membership_{DAY}.csv"
    write_snapshot(vintage / member_name, (HERE / member_name).read_bytes())
    print(vintage)
    print(BARS_SHA, MANIFEST_SHA)


if __name__ == "__main__":
    main()
